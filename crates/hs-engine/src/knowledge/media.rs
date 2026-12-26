//! Bounded media preparation for knowledge-bank ingestion (D-108).
//! Image conversion uses the native image codecs. PDF and time-based media use
//! optional Poppler and `FFmpeg` executables, with capped output and cancellation.
use hs_core::{Error, RequestContext, Result, config::HindsightConfig};
use image::{
    DynamicImage, GenericImageView, ImageDecoder, ImageFormat, ImageReader, RgbImage,
    imageops::FilterType,
};
use serde::Deserialize;
use std::{io::Cursor, path::Path, process::Stdio, time::Duration};
use tokio::{io::AsyncReadExt, process::Command};

const MIB: usize = 1024 * 1024;
const PROCESS_TIMEOUT: Duration = Duration::from_secs(180);
const MAX_IMAGE_SIDE: u32 = 3072;
const MIN_IMAGE_SIDE: u32 = 256;
const MAX_CLIP_COUNT: usize = 10_000;
// Demuxers that accept external manifests or playlists are deliberately absent.
const MEDIA_FORMATS: &str = "mov,mp3,wav,flac,ogg,matroska,webm,avi,mpeg,mpegts,aac,asf,m4v,mp4,hevc,mpg,tiff_pipe,bmp_pipe,png_pipe,jpeg_pipe,webp_pipe,gif";
const INPUT_OPTIONS: &[&str] = &[
    "-v",
    "error",
    "-protocol_whitelist",
    "file,pipe",
    "-format_whitelist",
    MEDIA_FORMATS,
    "-max_alloc",
    "268435456",
];
fn transcode_options() -> Vec<&'static str> {
    let mut options = INPUT_OPTIONS.to_vec();
    options.extend(["-nostdin", "-threads", "1", "-filter_threads", "1"]);
    options
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MediaKind {
    Pdf,
    Image,
    Audio,
    Video,
}

pub(super) struct MediaPassage {
    pub modality: &'static str,
    pub mime: &'static str,
    pub data: Vec<u8>,
    pub text: Option<String>,
    pub page: Option<i32>,
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub bands: Vec<Vec<u8>>,
}
impl MediaPassage {
    fn image(data: Vec<u8>, mime: &'static str, page: i32) -> Self {
        Self {
            modality: "image",
            mime,
            data,
            text: None,
            page: Some(page),
            start_ms: None,
            end_ms: None,
            bands: Vec::new(),
        }
    }
    fn asset_size(&self) -> usize {
        self.data
            .len()
            .saturating_add(self.bands.iter().map(Vec::len).sum::<usize>())
    }
    fn byte_size(&self) -> usize {
        self.asset_size()
            .saturating_add(self.text.as_ref().map_or(0, String::len))
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::BadRequest(message.into())
}
fn size_limit(config: &HindsightConfig) -> Result<usize> {
    usize::try_from(config.kb_ingest_memory_budget_mb)
        .ok()
        .filter(|&n| n > 0)
        .and_then(|n| n.checked_mul(MIB))
        .ok_or_else(|| invalid("Invalid knowledge ingestion memory budget"))
}
fn push_passage(
    passages: &mut Vec<MediaPassage>,
    remaining: &mut usize,
    passage: MediaPassage,
) -> Result<()> {
    reserve_bytes(remaining, passage.byte_size())?;
    passages.push(passage);
    Ok(())
}
fn reserve_bytes(remaining: &mut usize, bytes: usize) -> Result<()> {
    *remaining = remaining
        .checked_sub(bytes)
        .ok_or_else(|| invalid("Knowledge media exceeds the ingestion memory budget"))?;
    Ok(())
}

/// Start a known converter without a shell. Only the generated local path is
/// passed as an input. Child output is read incrementally under the byte limit.
async fn capture(
    program: &str,
    args: &[&str],
    limit: usize,
    ctx: &RequestContext,
) -> Result<Vec<u8>> {
    ctx.check_cancelled()?;
    if limit == 0 {
        return Err(invalid(
            "Knowledge media exceeds the ingestion memory budget",
        ));
    }
    let mut child = Command::new(program)
        .args(args)
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|error| Error::Upstream(format!("Could not start {program}: {error}")))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow::anyhow!("Missing converter output pipe"))?;
    let read_limit = u64::try_from(limit)
        .map_err(anyhow::Error::from)?
        .saturating_add(1);
    let run = async {
        let mut output = Vec::new();
        stdout
            .take(read_limit)
            .read_to_end(&mut output)
            .await
            .map_err(anyhow::Error::from)?;
        if output.len() > limit {
            return Err(invalid(
                "Knowledge media exceeds the ingestion memory budget",
            ));
        }
        let status = child.wait().await.map_err(anyhow::Error::from)?;
        if !status.success() {
            return Err(invalid(format!("{program} could not decode the media")));
        }
        Ok(output)
    };
    let result = tokio::select! {
        () = ctx.cancel.cancelled() => Err(Error::Cancelled),
        result = tokio::time::timeout(PROCESS_TIMEOUT, run) => result.unwrap_or_else(|_| Err(Error::Upstream(format!("{program} conversion timed out")))),
    };
    // Reap cancelled or oversized subprocesses before releasing their staging
    // directory. kill_on_drop remains the fallback if the task itself is aborted.
    if result.is_err()
        && child.try_wait().ok().flatten().is_none()
        && let Err(error) = child.kill().await
    {
        tracing::warn!(%error, program, "Could not terminate media converter");
    }
    result
}

fn png(image: &DynamicImage) -> Result<Vec<u8>> {
    let mut output = Cursor::new(Vec::new());
    image
        .write_to(&mut output, ImageFormat::Png)
        .map_err(anyhow::Error::from)?;
    Ok(output.into_inner())
}

// Read dimensions before decoding. The pixel-count limit also covers very tall
// or wide images that individually satisfy the width/height checks.
fn raster(
    input: &[u8],
    max_pixels: u64,
    limit: usize,
) -> Result<Option<(ImageFormat, DynamicImage)>> {
    let mut reader = ImageReader::new(Cursor::new(input))
        .with_guessed_format()
        .map_err(anyhow::Error::from)?;
    let Some(
        format @ (ImageFormat::Png
        | ImageFormat::Jpeg
        | ImageFormat::WebP
        | ImageFormat::Gif
        | ImageFormat::Bmp),
    ) = reader.format()
    else {
        return Ok(None);
    };
    let unreadable = |error: image::ImageError| invalid(format!("Unreadable image: {error}"));
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(u64::try_from(limit).map_err(anyhow::Error::from)?);
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder().map_err(unreadable)?;
    let (width, height) = decoder.dimensions();
    if u64::from(width) * u64::from(height) > max_pixels || width == 0 || height == 0 {
        return Err(invalid("Image exceeds the knowledge pixel limit"));
    }
    // Account for the output allocation, as ImageReader::decode does, without
    // opening a second decoder after inspecting the header.
    limits.reserve(decoder.total_bytes()).map_err(unreadable)?;
    decoder.set_limits(limits).map_err(unreadable)?;
    let image = DynamicImage::from_decoder(decoder).map_err(unreadable)?;
    Ok(Some((format, image)))
}

fn image_passage(input: Vec<u8>, max_pixels: u64, limit: usize) -> Result<Option<MediaPassage>> {
    let Some((format, image)) = raster(&input, max_pixels, limit)? else {
        return Ok(None);
    };
    let (width, height) = image.dimensions();
    let small = width.min(height) < MIN_IMAGE_SIDE;
    let alpha = image.color().has_alpha();
    if !small && !alpha && width.max(height) <= MAX_IMAGE_SIDE {
        let mime = match format {
            ImageFormat::Png => Some("image/png"),
            ImageFormat::Jpeg => Some("image/jpeg"),
            ImageFormat::WebP => Some("image/webp"),
            _ => None,
        };
        if let Some(mime) = mime {
            return Ok(Some(MediaPassage::image(input, mime, 1)));
        }
    }
    // Enlarge small images for a model's visual tokenizer but bound both sides.
    let requested = if small {
        f64::from(MIN_IMAGE_SIDE.div_ceil(width.min(height)))
    } else {
        1.0
    };
    let scale = requested.min(f64::from(MAX_IMAGE_SIDE) / f64::from(width.max(height)));
    let dimensions = (scaled(width, scale), scaled(height, scale));
    let image = if dimensions == (width, height) {
        image
    } else {
        image.resize_exact(
            dimensions.0,
            dimensions.1,
            if small {
                FilterType::Nearest
            } else {
                FilterType::Triangle
            },
        )
    };
    let image = if alpha || small {
        flatten(image)
    } else {
        DynamicImage::ImageRgb8(image.into_rgb8())
    };
    Ok(Some(MediaPassage::image(png(&image)?, "image/png", 1)))
}
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Positive dimensions bounded by MAX_IMAGE_SIDE.
fn scaled(side: u32, scale: f64) -> u32 {
    (f64::from(side) * scale)
        .round()
        .clamp(1.0, f64::from(MAX_IMAGE_SIDE)) as u32
}

fn flatten(image: DynamicImage) -> DynamicImage {
    let rgba = image.into_rgba8();
    let (sum, count) = rgba
        .pixels()
        .filter(|p| p.0[3] >= 128)
        .fold((0u64, 0u64), |(sum, n), p| {
            let [r, g, b, _] = p.0;
            (
                sum + 299 * u64::from(r) + 587 * u64::from(g) + 114 * u64::from(b),
                n + 1000,
            )
        });
    let background = if count == 0 {
        128
    } else if sum / count > 128 {
        32
    } else {
        224
    };
    let mut rgb = RgbImage::new(rgba.width(), rgba.height());
    for (out, pixel) in rgb.pixels_mut().zip(rgba.pixels()) {
        let alpha = u16::from(pixel.0[3]);
        for (channel, src) in out.0.iter_mut().zip(pixel.0) {
            *channel = u8::try_from((u16::from(src) * alpha + background * (255 - alpha)) / 255)
                .unwrap_or(0);
        }
    }
    DynamicImage::ImageRgb8(rgb)
}

/// Produce the reference reranker's bounded JPEG representation of a visual hit
/// or a query image. Keep the original PNG or image in knowledge storage.
pub(super) async fn rerank_picture(data: Vec<u8>, query: bool) -> Result<Option<Vec<u8>>> {
    prepare_picture(data, query, None).await
}

pub(super) async fn prepare_picture(
    data: Vec<u8>,
    query: bool,
    permit: Option<tokio::sync::OwnedSemaphorePermit>,
) -> Result<Option<Vec<u8>>> {
    tokio::task::spawn_blocking(move || {
        const JUDGE_SIDE: u32 = 1024;
        const SIDES: std::ops::RangeInclusive<u32> = 280..=1568;
        // Keep the slot until the blocking decoder finishes, even after cancellation.
        let _permit = permit;
        let Some((_, image)) = raster(&data, 178_000_000, 128 * MIB)? else {
            return Ok(None);
        };
        let mut image = DynamicImage::ImageRgb8(image.into_rgb8());
        if image.width().max(image.height()) > JUDGE_SIDE {
            image = image.thumbnail(JUDGE_SIDE, JUDGE_SIDE);
        }
        let short = image.width().min(image.height());
        if query && short < *SIDES.start() {
            let scale = f64::from(*SIDES.start()) / f64::from(short);
            let (width, height) = (scaled(image.width(), scale), scaled(image.height(), scale));
            if !SIDES.contains(&width) || !SIDES.contains(&height) {
                return Ok(None);
            }
            image = image.resize_exact(width, height, FilterType::Lanczos3);
        }
        if !SIDES.contains(&image.width()) || !SIDES.contains(&image.height()) {
            return Ok(None);
        }
        let mut output = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut output, 85)
            .encode_image(&image)
            .map_err(anyhow::Error::from)?;
        Ok(Some(output))
    })
    .await
    .map_err(anyhow::Error::from)?
}

#[derive(Deserialize)]
struct Probe {
    format: Option<ProbeFormat>,
    #[serde(default)]
    streams: Vec<ProbeStream>,
}
#[derive(Deserialize)]
struct ProbeFormat {
    duration: Option<String>,
}
#[derive(Deserialize)]
struct ProbeStream {
    codec_type: String,
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
}

async fn probe(path: &str, ctx: &RequestContext) -> Result<Probe> {
    let mut args = INPUT_OPTIONS.to_vec();
    args.extend([
        "-show_entries",
        "format=duration:stream=codec_type,width,height,avg_frame_rate,r_frame_rate",
        "-of",
        "json",
        path,
    ]);
    let output = capture("ffprobe", &args, MIB, ctx).await?;
    serde_json::from_slice(&output).map_err(|_| invalid("Unreadable media metadata"))
}
async fn media_image(
    path: &str,
    max_pixels: u64,
    limit: usize,
    ctx: &RequestContext,
) -> Result<MediaPassage> {
    let info = probe(path, ctx).await?;
    let (width, height) = info
        .streams
        .iter()
        .find_map(|s| Some((s.width?, s.height?)))
        .ok_or_else(|| invalid("Unreadable image dimensions"))?;
    if u64::from(width) * u64::from(height) > max_pixels || width == 0 || height == 0 {
        return Err(invalid("Image exceeds the knowledge pixel limit"));
    }
    let filter = "scale=w='min(3072,iw)':h='min(3072,ih)':force_original_aspect_ratio=decrease";
    let mut args = transcode_options();
    args.extend([
        "-i",
        path,
        "-map",
        "0:v:0",
        "-frames:v",
        "1",
        "-vf",
        filter,
        "-f",
        "image2pipe",
        "-c:v",
        "png",
        "pipe:1",
    ]);
    let output = capture("ffmpeg", &args, limit, ctx).await?;
    if output.is_empty() {
        return Err(invalid("Unreadable image"));
    }
    let result = tokio::task::spawn_blocking(move || image_passage(output, max_pixels, limit))
        .await
        .map_err(anyhow::Error::from)??;
    result.ok_or_else(|| invalid("Image converter returned unsupported output"))
}

fn page_images(sharp: Vec<u8>, pixels: u32, bands: bool) -> Result<(Vec<u8>, Vec<Vec<u8>>)> {
    if !bands {
        return Ok((sharp, Vec::new()));
    }
    let image = image::load_from_memory_with_format(&sharp, ImageFormat::Png)
        .map_err(anyhow::Error::from)?;
    let (width, height) = image.dimensions();
    let mut slices = Vec::with_capacity(3);
    for start in [0, height / 4, height / 2] {
        slices.push(png(&image.crop_imm(
            0,
            start,
            width,
            (height - start).min((height / 2).max(1)),
        ))?);
    }
    let page = png(&image.thumbnail(pixels, pixels))?;
    Ok((page, slices))
}

async fn render_pdf_batch(
    path: &str,
    pages: std::ops::RangeInclusive<i32>,
    render_size: &str,
    ctx: &RequestContext,
) -> Result<Vec<(i32, std::path::PathBuf)>> {
    let folder = Path::new(path)
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Missing PDF staging folder"))?;
    let prefix = folder.join("page");
    let prefix = prefix
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Non-UTF-8 converter output path"))?;
    capture(
        "pdftoppm",
        &[
            "-f",
            &pages.start().to_string(),
            "-l",
            &pages.end().to_string(),
            "-forcenum",
            "-scale-to",
            render_size,
            "-png",
            path,
            prefix,
        ],
        64 * 1024,
        ctx,
    )
    .await?;
    let mut outputs = tokio::fs::read_dir(folder)
        .await
        .map_err(anyhow::Error::from)?;
    let mut images = Vec::new();
    while let Some(entry) = outputs.next_entry().await.map_err(anyhow::Error::from)? {
        let filename = entry.file_name();
        if let Some(number) = filename
            .to_str()
            .and_then(|name| name.strip_prefix("page-"))
            .and_then(|name| name.strip_suffix(".png"))
            .and_then(|name| name.parse::<i32>().ok())
        {
            images.push((number, entry.path()));
        }
    }
    images.sort_unstable_by_key(|(number, _)| *number);
    if !images.iter().map(|(number, _)| *number).eq(pages) {
        return Err(invalid("PDF converter omitted a page"));
    }
    Ok(images)
}

async fn pdf_pages(
    path: &str,
    config: &HindsightConfig,
    mut remaining: usize,
    ctx: &RequestContext,
) -> Result<Vec<MediaPassage>> {
    let info = capture("pdfinfo", &[path], MIB, ctx).await?;
    let pages = String::from_utf8_lossy(&info)
        .lines()
        .find_map(|line| line.strip_prefix("Pages:")?.trim().parse::<i32>().ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("Unreadable PDF page count"))?;
    if i64::from(pages) > config.kb_max_pdf_pages {
        return Err(invalid(format!(
            "PDF has {pages} pages; the limit is {}",
            config.kb_max_pdf_pages
        )));
    }
    let pixels = u32::try_from(config.kb_pdf_page_pixels)
        .ok()
        .filter(|n| (1..=4096).contains(n))
        .ok_or_else(|| invalid("Invalid PDF rendering size"))?;
    let bands = config.kb_pdf_bands;
    let render_pixels = if bands { pixels.max(2048) } else { pixels };
    let render_size = render_pixels.to_string();
    let text = capture("pdftotext", &["-enc", "UTF-8", path, "-"], remaining, ctx).await?;
    let text = String::from_utf8(text)
        .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned());
    let page_text: Vec<_> = text
        .split('\x0c')
        .take(usize::try_from(pages).map_err(anyhow::Error::from)?)
        .map(|page| {
            let page = page.trim();
            (!page.is_empty()).then(|| {
                let mut page = page.to_owned();
                if page.contains('\0') {
                    page.retain(|ch| ch != '\0');
                }
                page
            })
        })
        .collect();
    drop(text);
    reserve_bytes(
        &mut remaining,
        page_text.iter().flatten().map(String::len).sum(),
    )?;
    let mut page_text = page_text.into_iter();
    // Poppler can render several pages from one parsed document. Bound the
    // staged raster work by the memory budget and a small page batch, then
    // load and remove each PNG individually.
    let raw_bytes = usize::try_from(render_pixels)
        .map_err(anyhow::Error::from)?
        .pow(2)
        .saturating_mul(4);
    let mut passages = Vec::new();
    let mut page = 1;
    while page <= pages {
        let count =
            i32::try_from((remaining / raw_bytes).clamp(1, 8)).map_err(anyhow::Error::from)?;
        let last = pages.min(page.saturating_add(count - 1));
        let images = render_pdf_batch(path, page..=last, &render_size, ctx).await?;
        for (number, path) in images {
            ctx.check_cancelled()?;
            let bytes = tokio::fs::metadata(&path)
                .await
                .map_err(anyhow::Error::from)?
                .len();
            if bytes == 0 || bytes > u64::try_from(remaining).map_err(anyhow::Error::from)? {
                return Err(invalid(
                    "Rendered PDF page exceeds the ingestion memory budget",
                ));
            }
            let raw = tokio::fs::read(&path).await.map_err(anyhow::Error::from)?;
            tokio::fs::remove_file(&path)
                .await
                .map_err(anyhow::Error::from)?;
            let (data, bands) =
                tokio::task::spawn_blocking(move || page_images(raw, pixels, bands))
                    .await
                    .map_err(anyhow::Error::from)??;
            let mut passage = MediaPassage::image(data, "image/png", number);
            passage.text = page_text.next().flatten();
            passage.bands = bands;
            reserve_bytes(&mut remaining, passage.asset_size())?;
            passages.push(passage);
        }
        if last == pages {
            break;
        }
        page = last + 1;
    }
    Ok(passages)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Window {
    start: f64,
    end: f64,
}
fn windows(duration: f64, window: f64, overlap: f64) -> Result<Vec<Window>> {
    if !duration.is_finite()
        || duration <= 0.0
        || !window.is_finite()
        || window <= 0.0
        || !overlap.is_finite()
        || overlap < 0.0
    {
        return Err(invalid("Invalid media duration or window"));
    }
    let step = (window - overlap.min(window / 2.0)).max(1.0);
    let mut spans = Vec::new();
    let mut start = 0.0;
    loop {
        let end = (start + window).min(duration);
        spans.push(Window { start, end });
        if end >= duration {
            break;
        }
        if spans.len() >= MAX_CLIP_COUNT {
            return Err(invalid("Media requires too many windows"));
        }
        start += step;
    }
    if spans.len() > 1
        && spans
            .last()
            .is_some_and(|span| span.end - span.start < window / 3.0)
    {
        let tail = spans
            .pop()
            .ok_or_else(|| anyhow::anyhow!("Missing media window"))?;
        if let Some(previous) = spans.last_mut() {
            previous.end = tail.end;
        }
    }
    Ok(spans)
}
fn seconds(value: i64) -> Result<f64> {
    u32::try_from(value)
        .map(f64::from)
        .map_err(|_| invalid("Invalid media time limit"))
}

#[allow(clippy::cast_possible_truncation)] // Duration is finite, validated against a bounded millisecond range.
fn millis(seconds: f64) -> i64 {
    (seconds * 1000.0) as i64
}

fn frame_rate(value: &str) -> Option<f64> {
    let (count, scale) = value.split_once('/')?;
    let rate = count.parse::<f64>().ok()? / scale.parse::<f64>().ok()?;
    (rate.is_finite() && rate > 0.0).then_some(rate)
}
fn video_work(stream: &ProbeStream, spans: &[Window]) -> f64 {
    let fps = stream
        .avg_frame_rate
        .as_deref()
        .and_then(frame_rate)
        .or_else(|| stream.r_frame_rate.as_deref().and_then(frame_rate))
        .unwrap_or(30.0);
    let frame_work =
        |width: u32, height: u32| 1.0 + f64::from(width) * f64::from(height) / 9_500_000.0;
    let decoded: f64 = spans.iter().map(|span| span.end - span.start).sum();
    decoded * fps * frame_work(stream.width.unwrap_or(1920), stream.height.unwrap_or(1080))
        / (30.0 * frame_work(1920, 1080))
}

async fn encode_clip(
    path: &str,
    span: Window,
    video: bool,
    audio: bool,
    remaining: usize,
    ctx: &RequestContext,
) -> Result<Vec<u8>> {
    let start = span.start.to_string();
    let length = (span.end - span.start).to_string();
    let mut args = transcode_options();
    args.extend(["-ss", &start, "-i", path, "-t", &length]);
    if video {
        args.extend([
            "-map",
            "0:v:0",
            "-vf",
            "scale=w='min(1920,iw)':h='min(480,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-threads",
            "1",
        ]);
    } else {
        args.push("-vn");
    }
    if audio {
        args.extend(["-map", "0:a:0", "-c:a", "aac", "-ac", "1", "-b:a", "64k"]);
    } else {
        args.push("-an");
    }
    args.extend([
        "-movflags",
        "+frag_keyframe+empty_moov+default_base_moof",
        "-f",
        "mp4",
        "pipe:1",
    ]);
    capture("ffmpeg", &args, remaining, ctx).await
}

async fn media_clips(
    path: &str,
    kind: MediaKind,
    config: &HindsightConfig,
    mut remaining: usize,
    ctx: &RequestContext,
) -> Result<Vec<MediaPassage>> {
    let info = probe(path, ctx).await?;
    let duration = info
        .format
        .and_then(|f| f.duration)
        .and_then(|n| n.parse::<f64>().ok())
        .filter(|&n| n.is_finite() && n > 0.0 && n < f64::from(i32::MAX) / 1000.0)
        .ok_or_else(|| invalid("Could not read the media duration"))?;
    if duration > seconds(config.kb_max_media_seconds)? {
        return Err(invalid(format!(
            "Media is {duration:.0}s long; the limit is {}s",
            config.kb_max_media_seconds
        )));
    }
    let video_stream = if kind == MediaKind::Video {
        info.streams
            .iter()
            .find(|stream| stream.codec_type == "video")
    } else {
        None
    };
    let video = video_stream.is_some();
    let audio = info
        .streams
        .iter()
        .any(|stream| stream.codec_type == "audio");
    if !video && !audio {
        return Err(invalid("Media has no decodable audio or video track"));
    }
    let (window, modality, mime) = if video {
        (config.kb_video_window_seconds, "video", "video/mp4")
    } else {
        (config.kb_audio_window_seconds, "audio", "audio/mp4")
    };
    let spans = windows(
        duration,
        seconds(window)?,
        seconds(config.kb_media_overlap_seconds)?,
    )?;
    if let Some(stream) = video_stream
        && config.kb_max_video_work_seconds > 0
        && video_work(stream, &spans) > seconds(config.kb_max_video_work_seconds)?
    {
        return Err(invalid(
            "Video exceeds the configured conversion work limit",
        ));
    }
    let mut passages = Vec::new();
    for span in spans {
        let data = encode_clip(path, span, video, audio, remaining, ctx).await?;
        if data.is_empty() {
            continue;
        }
        push_passage(
            &mut passages,
            &mut remaining,
            MediaPassage {
                modality,
                mime,
                data,
                text: None,
                page: None,
                start_ms: Some(millis(span.start)),
                end_ms: Some(millis(span.end)),
                bands: Vec::new(),
            },
        )?;
    }
    if passages.is_empty() {
        return Err(invalid("Media contains no decodable windows"));
    }
    Ok(passages)
}

async fn temporary_input(input: &[u8]) -> Result<(tempfile::TempDir, String)> {
    let dir = tokio::task::spawn_blocking(tempfile::tempdir)
        .await
        .map_err(anyhow::Error::from)?
        .map_err(anyhow::Error::from)?;
    let path = dir.path().join(Path::new("source"));
    tokio::fs::write(&path, input)
        .await
        .map_err(anyhow::Error::from)?;
    let path = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Non-UTF-8 converter temporary path"))?
        .to_owned();
    Ok((dir, path))
}

/// Split media into the exact ordered passage types consumed by the ingest pipeline.
/// Output is bounded by the configured per-ingest memory budget.
pub(super) async fn split(
    input: &[u8],
    kind: MediaKind,
    config: &HindsightConfig,
    ctx: &RequestContext,
) -> Result<Vec<MediaPassage>> {
    let limit = size_limit(config)?;
    ctx.check_cancelled()?;
    let max_pixels = u64::try_from(config.kb_max_image_megapixels)
        .map_err(anyhow::Error::from)?
        .checked_mul(1_000_000)
        .ok_or_else(|| invalid("Invalid image pixel limit"))?;
    if kind == MediaKind::Image {
        let bytes = input.to_vec();
        if let Some(passage) =
            tokio::task::spawn_blocking(move || image_passage(bytes, max_pixels, limit))
                .await
                .map_err(anyhow::Error::from)??
        {
            if passage.byte_size() > limit {
                return Err(invalid(
                    "Knowledge media exceeds the ingestion memory budget",
                ));
            }
            return Ok(vec![passage]);
        }
    }
    let (_dir, path) = temporary_input(input).await?;
    match kind {
        MediaKind::Image => Ok(vec![media_image(&path, max_pixels, limit, ctx).await?]),
        MediaKind::Pdf => pdf_pages(&path, config, limit, ctx).await,
        MediaKind::Audio | MediaKind::Video => media_clips(&path, kind, config, limit, ctx).await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clips_overlap_and_fold_short_tail() {
        assert_eq!(
            windows(60.0, 60.0, 5.0).unwrap(),
            [Window {
                start: 0.0,
                end: 60.0
            }]
        );
        assert_eq!(
            windows(125.0, 60.0, 5.0).unwrap(),
            [
                Window {
                    start: 0.0,
                    end: 60.0
                },
                Window {
                    start: 55.0,
                    end: 125.0
                }
            ]
        );
        assert_eq!(
            windows(100.0, 60.0, 100.0).unwrap(),
            [
                Window {
                    start: 0.0,
                    end: 60.0
                },
                Window {
                    start: 30.0,
                    end: 90.0
                },
                Window {
                    start: 60.0,
                    end: 100.0
                }
            ]
        );
        assert!(windows(f64::NAN, 60.0, 5.0).is_err());
    }
    #[tokio::test]
    async fn small_transparent_image_is_rendered_and_bounded() {
        let input = png(&DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            8,
            8,
            image::Rgba([255, 255, 255, 0]),
        )))
        .unwrap();
        let ctx = RequestContext::default();
        let mut config = HindsightConfig::default();
        let output = split(&input, MediaKind::Image, &config, &ctx)
            .await
            .unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!((output[0].mime, output[0].page), ("image/png", Some(1)));
        let image = image::load_from_memory(&output[0].data).unwrap();
        assert_eq!(image.dimensions(), (256, 256));
        assert_eq!(image.into_rgb8().get_pixel(0, 0).0, [128, 128, 128]);
        config.kb_max_image_megapixels = 0;
        assert!(
            split(&input, MediaKind::Image, &config, &ctx)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    #[ignore = "requires Poppler pdfinfo, pdftotext and pdftoppm"]
    async fn pdf_has_page_image_text_and_bands() {
        let input = crate::files::parsers::pdf_fixture();
        let config = HindsightConfig {
            kb_pdf_bands: true,
            kb_pdf_page_pixels: 768,
            ..Default::default()
        };
        let output = split(&input, MediaKind::Pdf, &config, &RequestContext::default())
            .await
            .unwrap();
        assert_eq!(output.len(), 1);
        let page = &output[0];
        assert_eq!(
            (page.modality, page.mime, page.page),
            ("image", "image/png", Some(1))
        );
        assert!(page.text.as_deref().unwrap().contains("Hello PDF"));
        assert_eq!(page.bands.len(), 3);
        let image = image::load_from_memory(&page.data).unwrap();
        assert_eq!(image.width().max(image.height()), 768);
        for band in &page.bands {
            let band = image::load_from_memory(band).unwrap();
            assert!(band.height() < band.width());
        }
        let config = HindsightConfig {
            kb_max_pdf_pages: 0,
            ..config
        };
        assert!(
            split(&input, MediaKind::Pdf, &config, &RequestContext::default())
                .await
                .is_err()
        );
    }

    fn wav_fixture(seconds: u32) -> Vec<u8> {
        // 16 kHz mono, signed 16-bit PCM. The header documents all sample bounds.
        let samples = 16_000 * seconds;
        let data_bytes = samples * 2;
        let mut bytes = Vec::new();
        bytes.extend(b"RIFF");
        bytes.extend((36 + data_bytes).to_le_bytes());
        bytes.extend(b"WAVEfmt ");
        bytes.extend(16u32.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(16_000u32.to_le_bytes());
        bytes.extend(32_000u32.to_le_bytes());
        bytes.extend(2u16.to_le_bytes());
        bytes.extend(16u16.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend(data_bytes.to_le_bytes());
        bytes.resize(bytes.len() + usize::try_from(data_bytes).unwrap(), 0);
        bytes
    }

    #[tokio::test]
    #[ignore = "requires FFmpeg and ffprobe"]
    async fn audio_and_video_windows_have_expected_ranges() {
        let config = HindsightConfig {
            kb_audio_window_seconds: 2,
            kb_video_window_seconds: 2,
            kb_media_overlap_seconds: 1,
            ..Default::default()
        };
        let ctx = RequestContext::default();
        let raw = wav_fixture(5);
        let clips = split(&raw, MediaKind::Audio, &config, &ctx).await.unwrap();
        assert_eq!(
            clips
                .iter()
                .map(|c| (c.start_ms, c.end_ms))
                .collect::<Vec<_>>(),
            [
                (Some(0), Some(2000)),
                (Some(1000), Some(3000)),
                (Some(2000), Some(4000)),
                (Some(3000), Some(5000))
            ]
        );
        assert!(
            clips
                .iter()
                .all(|c| c.mime == "audio/mp4" && c.data.windows(4).any(|w| w == b"ftyp"))
        );
        let video = capture(
            "ffmpeg",
            &[
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=160x120:r=12",
                "-t",
                "3",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+frag_keyframe+empty_moov",
                "-f",
                "mp4",
                "pipe:1",
            ],
            MIB,
            &ctx,
        )
        .await
        .unwrap();
        let clips = split(&video, MediaKind::Video, &config, &ctx)
            .await
            .unwrap();
        assert_eq!(clips.len(), 2);
        assert_eq!((clips[0].start_ms, clips[0].end_ms), (Some(0), Some(2000)));
        assert!(
            clips
                .iter()
                .all(|c| c.modality == "video" && c.data.windows(4).any(|w| w == b"ftyp"))
        );
        let config = HindsightConfig {
            kb_max_media_seconds: 1,
            ..config
        };
        assert!(split(&raw, MediaKind::Audio, &config, &ctx).await.is_err());
    }
    #[tokio::test]
    async fn jpeg_reranker_enlarges_queries_and_skips_small_hits() {
        let input = png(&DynamicImage::ImageRgb8(RgbImage::new(100, 200))).unwrap();
        assert!(
            rerank_picture(input.clone(), false)
                .await
                .unwrap()
                .is_none()
        );
        let bytes = rerank_picture(input, true).await.unwrap().unwrap();
        assert_eq!(image::guess_format(&bytes).unwrap(), ImageFormat::Jpeg);
        assert_eq!(
            image::load_from_memory(&bytes).unwrap().dimensions(),
            (280, 560)
        );
    }
    #[test]
    fn video_work_scales_with_pixels_and_frames() {
        let frames = [Window {
            start: 0.0,
            end: 60.0,
        }];
        let mut stream = ProbeStream {
            codec_type: "video".into(),
            width: Some(1920),
            height: Some(1080),
            avg_frame_rate: Some("30/1".into()),
            r_frame_rate: None,
        };
        assert!((video_work(&stream, &frames) - 60.0).abs() < 1e-10);
        stream.width = Some(3840);
        stream.height = Some(2160);
        stream.avg_frame_rate = Some("60/1".into());
        assert!(video_work(&stream, &frames) > 180.0);
        assert_eq!(frame_rate("0/0"), None);
    }
    #[tokio::test]
    #[ignore = "requires standard local process utilities"]
    async fn converter_output_limit_and_cancellation_reap_child() {
        let ctx = RequestContext::default();
        assert!(matches!(
            capture("printf", &["1234"], 3, &ctx).await,
            Err(Error::BadRequest(_))
        ));
        let running = ctx.cancel.clone();
        let cancel = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            running.cancel();
        });
        let now = std::time::Instant::now();
        assert!(matches!(
            capture("sleep", &["30"], 1024, &ctx).await,
            Err(Error::Cancelled)
        ));
        assert!(now.elapsed() < Duration::from_secs(5));
        cancel.await.unwrap();
    }
    #[test]
    #[ignore = "paired release image-decoder benchmark"]
    fn benchmark_image_decoder_header_reuse() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(1536, 1024, |x, y| {
            image::Rgb([
                u8::try_from(x % 256).unwrap(),
                u8::try_from(y % 256).unwrap(),
                128,
            ])
        }));
        for format in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
            let mut input = Cursor::new(Vec::new());
            image.write_to(&mut input, format).unwrap();
            let input = input.into_inner();
            let old = || {
                let reader = ImageReader::with_format(Cursor::new(&input), format);
                let (width, height) = reader.into_dimensions().unwrap();
                assert!(u64::from(width) * u64::from(height) <= 178_000_000);
                let mut reader = ImageReader::with_format(Cursor::new(&input), format);
                let mut limits = image::Limits::default();
                limits.max_alloc = Some(128 * 1024 * 1024);
                reader.limits(limits);
                reader.decode().unwrap()
            };
            let new = || raster(&input, 178_000_000, 128 * MIB).unwrap().unwrap().1;
            let expected = old();
            let got = new();
            assert_eq!(expected.as_bytes(), got.as_bytes());
            let mut samples = [Vec::new(), Vec::new()];
            for round in 0..11 {
                for revised in [round % 2 == 0, round % 2 != 0] {
                    let start = std::time::Instant::now();
                    let output = if revised { new() } else { old() };
                    samples[usize::from(revised)].push(start.elapsed());
                    assert_eq!(expected.as_bytes(), output.as_bytes());
                }
            }
            for values in &mut samples {
                values.sort_unstable();
            }
            eprintln!(
                "doc15 image {format:?}: {:?} -> {:?}",
                samples[0][5], samples[1][5]
            );
        }
    }
    #[tokio::test]
    #[ignore = "requires Poppler pdfinfo, pdftotext and pdftoppm"]
    async fn pdf_batches_preserve_numeric_page_order() {
        let input = crate::files::parsers::pdf_fixture_pages(10);
        let config = HindsightConfig {
            kb_pdf_page_pixels: 256,
            ..Default::default()
        };
        let pages = split(&input, MediaKind::Pdf, &config, &RequestContext::default())
            .await
            .unwrap();
        assert_eq!(pages.len(), 10);
        for (i, page) in pages.iter().enumerate() {
            assert_eq!(page.page, Some(i32::try_from(i + 1).unwrap()));
            assert_eq!(page.text.as_deref(), Some("Hello PDF"));
            assert_eq!(page.data, pages[0].data);
        }
    }
}
