//! CPU port of text2date 0.1.3's byte encoder and greedy meaning-code decoder.

use anyhow::{Context, bail, ensure};
use half::f16;
use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use safetensors::{Dtype, SafeTensors};

pub(super) const MAX_BYTES: usize = 256;
const MAX_OUT: usize = 24;
const WIDTH: usize = 256;
const HEADS: usize = 4;
const ENCODER_LAYERS: usize = 6;
const STRIDE: usize = 4;
const BOS: usize = 1;
const EOS: usize = 2;

pub(super) struct Model {
    bytes: Array2<f32>,
    tokens: Array2<f32>,
    vocabulary: Vec<String>,
    conv1: Conv,
    conv2: Conv,
    enc_position: Array2<f32>,
    dec_position: Array2<f32>,
    encoder: Vec<Encoder>,
    decoder: Decoder,
    out: Linear,
}

struct Linear {
    weights: Array2<f32>,
    bias: Array1<f32>,
}

impl Linear {
    fn read(
        tensors: &SafeTensors<'_>,
        key: &str,
        input: usize,
        output: usize,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            weights: matrix(tensors, &format!("{key}.w"), input, output)?,
            bias: vector(tensors, &format!("{key}.b"), output)?,
        })
    }

    fn run(&self, values: &ArrayView2<'_, f32>) -> Array2<f32> {
        values.dot(&self.weights) + &self.bias
    }

    fn fold(mut self, tensors: &SafeTensors<'_>, norm: &str) -> anyhow::Result<Self> {
        let gain = vector(tensors, &format!("{norm}.g"), WIDTH)?;
        let shift = vector(tensors, &format!("{norm}.b"), WIDTH)?;
        self.bias += &shift.dot(&self.weights);
        self.weights *= &gain.insert_axis(Axis(1));
        Ok(self)
    }

    fn scale_query(mut self, width: usize) -> Self {
        // The released configuration has four heads with 64 coordinates each.
        self.weights
            .slice_mut(s![.., ..width])
            .mapv_inplace(|v| v * 0.125);
        self.bias.slice_mut(s![..width]).mapv_inplace(|v| v * 0.125);
        self
    }
}

struct Conv {
    linear: Linear,
    channels: usize,
    kernel: usize,
    stride: usize,
}

impl Conv {
    fn read(
        tensors: &SafeTensors<'_>,
        name: &str,
        channels: usize,
        stride: usize,
    ) -> anyhow::Result<Self> {
        let kernel = 5;
        let weights = floats(tensors, &format!("{name}.w"), &[WIDTH, channels, kernel])?;
        let weights = Array2::from_shape_vec((WIDTH, channels * kernel), weights)?
            .reversed_axes()
            .as_standard_layout()
            .into_owned();
        let bias = vector(tensors, &format!("{name}.b"), WIDTH)?;
        Ok(Self {
            linear: Linear { weights, bias },
            channels,
            kernel,
            stride,
        })
    }

    fn run(&self, input: &Array2<f32>) -> Array2<f32> {
        let pad = self.kernel / 2;
        let windows = input.nrows().div_ceil(self.stride);
        let matrix = Array2::from_shape_fn((windows, self.channels * self.kernel), |(row, col)| {
            let offset = row * self.stride + col % self.kernel;
            offset
                .checked_sub(pad)
                .and_then(|time| input.get((time, col / self.kernel)))
                .copied()
                .unwrap_or_default()
        });
        self.linear
            .run(&matrix.view())
            .mapv_into(|value| value.max(0.0))
    }
}

struct FeedForward {
    inner: Linear,
    outer: Linear,
}

impl FeedForward {
    fn read(tensors: &SafeTensors<'_>, layer: &str, norm: &str) -> anyhow::Result<Self> {
        let shape = tensors.tensor(&format!("{layer}.f1.b"))?;
        let &[hidden] = shape.shape() else {
            bail!("Invalid feed-forward width for {layer}");
        };
        ensure!(
            (1..=1024).contains(&hidden),
            "Invalid feed-forward width for {layer}"
        );
        Ok(Self {
            inner: Linear::read(tensors, &format!("{layer}.f1"), WIDTH, hidden)?
                .fold(tensors, &format!("{layer}.{norm}"))?,
            outer: Linear::read(tensors, &format!("{layer}.f2"), hidden, WIDTH)?,
        })
    }

    fn run(&self, values: &Array2<f32>) -> Array2<f32> {
        let inner = self
            .inner
            .run(&normalize(values).view())
            .mapv_into(|value| value.max(0.0));
        self.outer.run(&inner.view())
    }
}

struct Encoder {
    qkv: Linear,
    out: Linear,
    ff: FeedForward,
}

impl Encoder {
    fn run(&self, mut values: Array2<f32>) -> Array2<f32> {
        let qkv = self.qkv.run(&normalize(&values).view());
        let output = attention(&qkv.slice(s![.., ..WIDTH]), &qkv.slice(s![.., WIDTH..]));
        values += &self.out.run(&output.view());
        values += &self.ff.run(&values);
        values
    }
}

struct Decoder {
    qkv: Linear,
    out: Linear,
    cross_query: Linear,
    cross_kv: Linear,
    cross_out: Linear,
    ff: FeedForward,
}

impl Decoder {
    fn step(
        &self,
        mut values: Array2<f32>,
        cross: &Array2<f32>,
        cache: &mut Array2<f32>,
        step: usize,
    ) -> Array2<f32> {
        let qkv = self.qkv.run(&normalize(&values).view());
        cache.row_mut(step).assign(&qkv.slice(s![0, WIDTH..]));
        let attend = attention(&qkv.slice(s![.., ..WIDTH]), &cache.slice(s![..=step, ..]));
        values += &self.out.run(&attend.view());
        let query = self.cross_query.run(&normalize(&values).view());
        let attend = attention(&query.view(), &cross.view());
        values += &self.cross_out.run(&attend.view());
        values += &self.ff.run(&values);
        values
    }
}

impl Model {
    pub(super) fn load(data: &[u8]) -> anyhow::Result<Self> {
        let tensors = SafeTensors::deserialize(data).context("reading hs-date-1 safetensors")?;
        let config = tensors.tensor("config")?;
        let expected = [4_i64, 6, 1, 4].map(i64::to_le_bytes);
        ensure!(
            config.dtype() == Dtype::I64
                && config.shape() == [4]
                && config.data() == expected.as_flattened(),
            "Unsupported hs-date-1 architecture"
        );
        let vocabulary = vocabulary();
        let tokens = matrix(&tensors, "tok_emb", vocabulary.len(), WIDTH)?;
        let out = Linear {
            weights: tokens.t().as_standard_layout().into_owned(),
            bias: Array1::zeros(vocabulary.len()),
        }
        .fold(&tensors, "dec_ln")?;
        let mut encoder = Vec::with_capacity(ENCODER_LAYERS);
        for index in 0..ENCODER_LAYERS {
            let layer = format!("enc{index}");
            encoder.push(Encoder {
                qkv: Linear::read(&tensors, &format!("{layer}.qkv"), WIDTH, WIDTH * 3)?
                    .fold(&tensors, &format!("{layer}.ln1"))?
                    .scale_query(WIDTH),
                out: Linear::read(&tensors, &format!("{layer}.o"), WIDTH, WIDTH)?,
                ff: FeedForward::read(&tensors, &layer, "ln2")?,
            });
        }
        let decoder = Decoder {
            qkv: Linear::read(&tensors, "dec0.qkv", WIDTH, WIDTH * 3)?
                .fold(&tensors, "dec0.ln1")?
                .scale_query(WIDTH),
            out: Linear::read(&tensors, "dec0.o", WIDTH, WIDTH)?,
            cross_query: Linear::read(&tensors, "dec0.q", WIDTH, WIDTH)?
                .fold(&tensors, "dec0.ln2")?
                .scale_query(WIDTH),
            cross_kv: Linear::read(&tensors, "dec0.kv", WIDTH, WIDTH * 2)?
                .fold(&tensors, "enc_ln")?,
            cross_out: Linear::read(&tensors, "dec0.o2", WIDTH, WIDTH)?,
            ff: FeedForward::read(&tensors, "dec0", "ln3")?,
        };
        Ok(Self {
            bytes: matrix(&tensors, "byte_emb", 257, 64)?,
            tokens,
            vocabulary,
            conv1: Conv::read(&tensors, "conv1", 64, 1)?,
            conv2: Conv::read(&tensors, "conv2", WIDTH, STRIDE)?,
            enc_position: matrix(&tensors, "enc_pos", 65, WIDTH)?,
            dec_position: matrix(&tensors, "dec_pos", 25, WIDTH)?,
            encoder,
            decoder,
            out,
        })
    }

    pub(super) fn code(&self, text: &str, minimum_confidence: f32) -> Option<String> {
        if text.trim().is_empty() {
            return None;
        }
        let byte_ids = text
            .bytes()
            .take(MAX_BYTES)
            .map(|byte| usize::from(byte) + 1)
            .collect::<Vec<_>>();
        let x = self.bytes.select(Axis(0), &byte_ids);
        let mut x = self.conv2.run(&self.conv1.run(&x));
        x += &self.enc_position.slice(s![..x.nrows(), ..]);
        for layer in &self.encoder {
            x = layer.run(x);
        }
        let cross = self.decoder.cross_kv.run(&normalize(&x).view());
        let mut cache = Array2::zeros((MAX_OUT, WIDTH * 2));
        let mut code: Vec<String> = Vec::new();
        let mut token = BOS;
        for step in 0..MAX_OUT {
            let row = &self.tokens.row(token) + &self.dec_position.row(step);
            let x = self
                .decoder
                .step(row.insert_axis(Axis(0)), &cross, &mut cache, step);
            let logits = self.out.run(&normalize(&x).view());
            let row = logits.row(0);
            let (next, &maximum) = row
                .iter()
                .enumerate()
                .reduce(|best, item| if item.1 > best.1 { item } else { best })?;
            let total = row.iter().map(|v| (v - maximum).exp()).sum::<f32>();
            // Sequence confidence is the minimum across steps, including EOS.
            if !total.is_finite() || total.recip() < minimum_confidence {
                return None;
            }
            token = next;
            if token == EOS {
                break;
            }
            let word = &self.vocabulary[token];
            if let Some(part) = word.strip_prefix(['M', 'D']).filter(|part| part.len() == 2)
                && let Some(previous) = code.last_mut()
            {
                previous.push('-');
                previous.push_str(part);
            } else {
                code.push(word.clone());
            }
        }
        Some(code.join(" "))
    }
}

fn normalize(values: &Array2<f32>) -> Array2<f32> {
    let mut normalized = values.clone();
    for mut row in normalized.rows_mut() {
        // Every normalization runs on a validated, 256-coordinate hidden state.
        let mean = row.sum() / 256.0;
        row -= mean;
        let scale = (row.dot(&row) / 256.0 + 1e-5).sqrt().recip();
        row *= scale;
    }
    normalized
}

fn attention(query: &ArrayView2<'_, f32>, kv: &ArrayView2<'_, f32>) -> Array2<f32> {
    let mut result = Array2::zeros((query.nrows(), WIDTH));
    for head in 0..HEADS {
        let begin = head * (WIDTH / HEADS);
        let end = begin + WIDTH / HEADS;
        let q = query.slice(s![.., begin..end]);
        let k = kv.slice(s![.., begin..end]);
        let v = kv.slice(s![.., WIDTH + begin..WIDTH + end]);
        let mut weights = q.dot(&k.t());
        for mut row in weights.rows_mut() {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            row.mapv_inplace(|value| (value - max).exp());
            let sum = row.sum();
            row /= sum;
        }
        result
            .slice_mut(s![.., begin..end])
            .assign(&weights.dot(&v));
    }
    result
}

fn matrix(
    tensors: &SafeTensors<'_>,
    key: &str,
    rows: usize,
    cols: usize,
) -> anyhow::Result<Array2<f32>> {
    Ok(Array2::from_shape_vec(
        (rows, cols),
        floats(tensors, key, &[rows, cols])?,
    )?)
}

fn vector(tensors: &SafeTensors<'_>, key: &str, size: usize) -> anyhow::Result<Array1<f32>> {
    Ok(Array1::from(floats(tensors, key, &[size])?))
}

fn floats(tensors: &SafeTensors<'_>, key: &str, shape: &[usize]) -> anyhow::Result<Vec<f32>> {
    let tensor = tensors
        .tensor(key)
        .with_context(|| format!("missing tensor {key}"))?;
    ensure!(tensor.shape() == shape, "Unexpected shape for {key}");
    let values: Vec<f32> = match tensor.dtype() {
        Dtype::F16 => tensor
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&value| f16::from_le_bytes(value).to_f32())
            .collect(),
        Dtype::F32 => tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&value| f32::from_le_bytes(value))
            .collect(),
        _ => bail!("Unexpected dtype for {key}"),
    };
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "Non-finite weights for {key}"
    );
    Ok(values)
}

fn vocabulary() -> Vec<String> {
    // Token IDs follow runtime.py in text2date 0.1.3. New ranges were appended.
    let mut words: Vec<_> = concat!("<pad> <bos> <eos> <unk> none now .. ; day week month quarter year ",
        "last next before after around early mid late h1 h2 recent otherday while longago couple few ",
        "weekend spring summer autumn winter q1 q2 q3 q4 * mon tue wed thu fri sat sun ",
        "jan feb mar apr may jun jul aug sep oct nov dec").split_whitespace().map(str::to_owned).collect();
    words.extend((-99..100).chain(1900..2100).map(|n| n.to_string()));
    words.extend((1900..2100).step_by(10).map(|year| format!("{year}s")));
    words.extend((1..=12).map(|month| format!("M{month:02}")));
    words.extend((1..=31).map(|day| format!("D{day:02}")));
    words.extend(
        "easter thanksgiving cny midautumn dragonboat ramadan eidfitr eidadha"
            .split_whitespace()
            .map(str::to_owned),
    );
    words.extend((1800..1900).chain(2100..2200).map(|year| year.to_string()));
    words.extend(
        (1800..1900)
            .step_by(10)
            .chain([2100])
            .map(|year| format!("{year}s")),
    );
    words.extend((-365..-99).chain(100..366).map(|n| n.to_string()));
    words
}
