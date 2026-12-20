//! Timestamp parsing and formatting shared by the retain and memory pipelines.

use jiff::{
    SignedDuration, Timestamp, ZonedDateTime,
    civil::{Date, DateTime, ISOWeekDate, Time, Weekday},
    tz::{Offset, TimeZone},
};

use crate::{Error, Result};

/// Format a UTC instant like Python's `datetime.isoformat()`, using six fractional
/// digits when microseconds are present and an explicit UTC offset.
#[must_use]
pub fn isoformat_utc(value: Timestamp) -> String {
    isoformat_zoned(value, &TimeZone::UTC)
}

/// Format an instant in the requested timezone using Python's ISO format.
///
/// # Panics
/// A failure writing to the in-memory `String` is an unreachable invariant violation.
#[must_use]
pub fn isoformat_zoned(value: Timestamp, timezone: &TimeZone) -> String {
    use jiff::fmt::temporal::DateTimePrinter;
    const SECONDS: DateTimePrinter = DateTimePrinter::new().precision(Some(0));
    const MICROS: DateTimePrinter = DateTimePrinter::new().precision(Some(6));
    let zoned = value.to_zoned_datetime(timezone.clone());
    let micros = zoned.subsec_nanosecond() / 1000;
    // The strftime representation also covers historical second offsets and
    // years outside Python's datetime range, so keep that exact fallback.
    if zoned.year() <= 0 || zoned.offset().seconds() % 60 != 0 {
        if micros == 0 {
            return zoned.strftime("%Y-%m-%dT%H:%M:%S%:z").to_string();
        }
        return zoned.strftime("%Y-%m-%dT%H:%M:%S%.6f%:z").to_string();
    }
    let mut text = String::with_capacity(32);
    let printer = if micros == 0 { &SECONDS } else { &MICROS };
    printer
        .print_timestamp_with_offset(&value, zoned.offset(), &mut text)
        .expect("writing the timestamp to a String is infallible");
    text
}

/// Serialize an optional instant using the public API's UTC datetime format.
/// # Errors
/// Propagates errors from the supplied serializer.
pub fn serialize_optional_timestamp<S: serde::Serializer>(
    value: &Option<Timestamp>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    match value {
        Some(value) => serializer.serialize_str(&isoformat_utc(*value)),
        None => serializer.serialize_none(),
    }
}

/// Serialize an instant using the public API's UTC datetime format.
/// # Errors
/// Propagates errors from the supplied serializer.
pub fn serialize_timestamp<S: serde::Serializer>(
    value: &Timestamp,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_str(&isoformat_utc(*value))
}

/// A timestamp supplied as an ISO string or an already parsed date and time.
#[derive(Clone, Debug)]
pub enum DateTimeInput<'a> {
    Iso(&'a str),
    Naive(DateTime),
    Zoned(ZonedDateTime),
    Instant(Timestamp),
}

impl<'a> From<&'a str> for DateTimeInput<'a> {
    fn from(value: &'a str) -> Self {
        Self::Iso(value)
    }
}

impl From<DateTime> for DateTimeInput<'_> {
    fn from(value: DateTime) -> Self {
        Self::Naive(value)
    }
}

impl From<ZonedDateTime> for DateTimeInput<'_> {
    fn from(value: ZonedDateTime) -> Self {
        Self::Zoned(value)
    }
}

impl From<Timestamp> for DateTimeInput<'_> {
    fn from(value: Timestamp) -> Self {
        Self::Instant(value)
    }
}

/// Read the current UTC time.
#[must_use]
pub fn utc_now() -> Timestamp {
    Timestamp::now()
}

/// Parse an ISO date or datetime. An offset embedded in the input takes
/// precedence over the bank's timezone. Bare dates denote local midnight.
///
/// # Errors
///
/// Returns [`Error::BadRequest`] for malformed timestamps or placeholder years.
pub fn parse_iso(value: &str, timezone: &TimeZone) -> Result<Timestamp> {
    parse_iso_with_date(value, timezone).map(|(timestamp, _)| timestamp)
}

/// Parse an ISO timestamp and retain the civil date written by the caller.
/// # Errors
/// Returns invalid timestamp errors as in [`parse_iso`].
pub fn parse_iso_with_date(value: &str, timezone: &TimeZone) -> Result<(Timestamp, Date)> {
    let (local, offset) = parse_iso_parts(value)
        .ok_or_else(|| Error::BadRequest("expected an ISO date or datetime".into()))?;
    validate_year(local.year())?;
    let timestamp = match offset {
        Some(offset) => Offset::UTC
            .to_timestamp(local)
            .and_then(|value| value.checked_sub(offset))
            .map_err(|_| Error::BadRequest("timestamp is out of range".into())),
        None => local_to_utc(local, timezone),
    }?;
    Ok((timestamp, local.date()))
}

/// Normalize an ISO string or datetime to UTC, interpreting naive values in the bank timezone.
///
/// # Errors
///
/// Returns [`Error::BadRequest`] for malformed timestamps or years outside 2–9998.
pub fn parse_datetime_flexible<'a>(
    value: impl Into<DateTimeInput<'a>>,
    timezone: &TimeZone,
) -> Result<Timestamp> {
    match value.into() {
        DateTimeInput::Iso(text) => parse_iso(text, timezone),
        DateTimeInput::Zoned(value) => {
            validate_year(value.datetime().year())?;
            Ok(value.timestamp())
        }
        DateTimeInput::Instant(value) => {
            validate_year(Offset::UTC.to_datetime(value).year())?;
            Ok(value)
        }
        DateTimeInput::Naive(value) => {
            validate_year(value.year())?;
            local_to_utc(value, timezone)
        }
    }
}

fn validate_year(year: i16) -> Result<()> {
    if !(2..=9998).contains(&year) {
        return Err(Error::BadRequest(format!(
            "Date year {year} is a placeholder, not a date."
        )));
    }
    Ok(())
}

fn parse_iso_parts(value: &str) -> Option<(DateTime, Option<SignedDuration>)> {
    let (date, tail) = parse_date(value)?;
    if tail.is_empty() {
        return Some((date.to_datetime(Time::MIN), None));
    }
    // datetime.fromisoformat permits any single Unicode character as the separator.
    let tail = tail.get(tail.chars().next()?.len_utf8()..)?;
    if let Some(clock) = tail.strip_suffix('Z') {
        return Some((
            date.to_datetime(parse_clock(clock)?.into_time()?),
            Some(SignedDuration::ZERO),
        ));
    }
    if let Some(index) = tail.find(['+', '-']) {
        let (clock, offset) = tail.split_at(index);
        return Some((
            date.to_datetime(parse_clock(clock)?.into_time()?),
            Some(parse_offset(offset)?),
        ));
    }
    Some((date.to_datetime(parse_clock(tail)?.into_time()?), None))
}

fn parse_offset(value: &str) -> Option<SignedDuration> {
    let clock = parse_clock(value.get(1..)?)?;
    // Python 3.11 normalizes offset components as a duration and special-cases
    // an offset with zero whole seconds, even when it contains a fraction.
    let seconds =
        i64::from(clock.hour) * 3600 + i64::from(clock.minute) * 60 + i64::from(clock.second);
    if seconds == 0 {
        return Some(SignedDuration::ZERO);
    }
    if seconds >= 86_400 {
        return None;
    }
    let micros = seconds * 1_000_000 + i64::from(clock.micros);
    let sign = if value.starts_with('-') { -1 } else { 1 };
    Some(SignedDuration::from_micros(sign * micros))
}

fn parse_date(value: &str) -> Option<(Date, &str)> {
    let shape = value.as_bytes().get(4..)?;
    let length = match shape {
        [b'-', b'W', _, _, b'-', digit, ..] if digit.is_ascii_digit() => 10,
        [b'-', b'W', ..] => 8,
        [b'W', _, _, digit, ..] if digit.is_ascii_digit() => 8,
        [b'W', ..] => 7,
        [b'-', ..] => 10,
        _ => 8,
    };
    let (date, tail) = value.split_at_checked(length)?;
    let date = if let Some((year, week)) = date.split_once('W') {
        let (week, weekday) = week.split_at_checked(2)?;
        let weekday = weekday.strip_prefix('-').unwrap_or(weekday);
        let weekday = if weekday.is_empty() {
            Weekday::Monday
        } else {
            Weekday::from_monday_one_offset(weekday.parse().ok()?).ok()?
        };
        ISOWeekDate::new(
            year.trim_end_matches('-').parse().ok()?,
            week.parse().ok()?,
            weekday,
        )
        .ok()?
        .date()
    } else {
        date.parse::<Date>().ok()?
    };
    Some((date, tail))
}

struct ClockParts {
    hour: i8,
    minute: i8,
    second: i8,
    micros: i32,
}

impl ClockParts {
    fn into_time(self) -> Option<Time> {
        Time::new(self.hour, self.minute, self.second, self.micros * 1000).ok()
    }
}

fn parse_clock(value: &str) -> Option<ClockParts> {
    let (clock, fraction) = value
        .split_once(['.', ','])
        .map_or((value, None), |(clock, fraction)| (clock, Some(fraction)));
    let (hour, minute, second) = match clock.as_bytes() {
        [_, _] => (clock, "00", "00"),
        [_, _, b':', _, _] => (clock.get(..2)?, clock.get(3..)?, "00"),
        [_, _, b':', _, _, b':', _, _] => (clock.get(..2)?, clock.get(3..5)?, clock.get(6..)?),
        [_, _, _, _] => (clock.get(..2)?, clock.get(2..)?, "00"),
        [_, _, _, _, _, _] => (clock.get(..2)?, clock.get(2..4)?, clock.get(4..)?),
        _ => return None,
    };
    if ![hour, minute, second]
        .into_iter()
        .all(|part| part.bytes().all(|digit| digit.is_ascii_digit()))
    {
        return None;
    }
    let micros = if let Some(fraction) = fraction {
        // Python 3.11 reads the decimal as fractional seconds in every clock form.
        if fraction.is_empty() || !fraction.bytes().all(|digit| digit.is_ascii_digit()) {
            return None;
        }
        let fraction = &fraction[..fraction.len().min(6)];
        fraction.parse::<i32>().ok()? * 10_i32.pow(6 - u32::try_from(fraction.len()).ok()?)
    } else {
        0
    };
    Some(ClockParts {
        hour: hour.parse().ok()?,
        minute: minute.parse().ok()?,
        second: second.parse().ok()?,
        micros,
    })
}

fn local_to_utc(value: DateTime, timezone: &TimeZone) -> Result<Timestamp> {
    // Compatible uses the pre-transition offset in gaps and the earlier
    // instant in folds, matching Python ZoneInfo with fold=0.
    timezone
        .to_timestamp(value)
        .map_err(|_| Error::BadRequest("local timestamp is out of range".into()))
}

/// Render the date label embedded in fact text using the date's local calendar.
#[must_use]
pub fn format_readable_date(value: &ZonedDateTime) -> String {
    value.strftime("%B %Y").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn bank_timezone() -> TimeZone {
        TimeZone::get("America/New_York").unwrap()
    }

    #[test]
    fn explicit_offset_beats_bank_zone() {
        let utc = parse_iso("2026-12-16T10:30+02:00", &bank_timezone()).unwrap();
        assert_eq!(utc.to_string(), "2026-12-16T08:30:00Z");
        assert_eq!(
            parse_iso("20261216T083000Z", &bank_timezone()).unwrap(),
            utc
        );
        assert_eq!(
            format_readable_date(&utc.to_zoned_datetime(TimeZone::UTC)),
            "December 2026"
        );
    }

    #[test]
    fn typed_values_keep_their_timestamp_and_calendar() {
        let tz = bank_timezone();
        let naive: DateTime = "2026-12-31T22:30:00".parse().unwrap();
        let zoned = naive.to_zoned_datetime(tz.clone()).unwrap();
        let instant: Timestamp = "2027-01-01T03:30:00Z".parse().unwrap();
        assert_eq!(format_readable_date(&zoned), "December 2026");
        assert_eq!(
            parse_datetime_flexible(zoned, &TimeZone::UTC).unwrap(),
            instant
        );
        assert_eq!(parse_datetime_flexible(naive, &tz).unwrap(), instant);
        assert_eq!(parse_datetime_flexible(instant, &tz).unwrap(), instant);
        assert_eq!(
            serde_json::to_value(instant).unwrap(),
            "2027-01-01T03:30:00Z"
        );
    }

    #[test]
    fn parses_python_iso_forms_and_precision() {
        for (input, utc) in [
            ("2026-W51", "2026-12-14T05:00:00Z"),
            ("2026W513☀08", "2026-12-16T13:00:00Z"),
            ("2026-12-16T08:30+03", "2026-12-16T05:30:00Z"),
            ("2026-12-16T08:30+0320", "2026-12-16T05:10:00Z"),
            ("2026-12-16T08:30+03:20:01.5", "2026-12-16T05:09:58.5Z"),
            (
                "2026-12-16T08:30:15,123456789Z",
                "2026-12-16T08:30:15.123456Z",
            ),
        ] {
            assert_eq!(
                parse_iso(input, &bank_timezone()).unwrap().to_string(),
                utc,
                "{input}"
            );
        }
    }

    #[test]
    fn parses_pinned_python_timestamp_fixtures() {
        #[derive(serde::Deserialize)]
        struct Fixture {
            input: String,
            utc: Option<Timestamp>,
        }

        let fixtures: Vec<Fixture> =
            serde_json::from_str(include_str!("../tests/golden/timestamps.json")).unwrap();
        for fixture in fixtures {
            let actual = parse_iso(&fixture.input, &bank_timezone());
            if let Some(utc) = fixture.utc {
                assert_eq!(actual.unwrap(), utc, "{}", fixture.input);
            } else {
                assert!(
                    matches!(actual, Err(Error::BadRequest(_))),
                    "{}",
                    fixture.input
                );
            }
        }
    }

    #[test]
    fn naive_dates_use_python_fold_zero() {
        for (local, utc) in [
            ("2026-03-08T02:30", "2026-03-08T07:30:00Z"),
            ("2026-11-01 01:30", "2026-11-01T05:30:00Z"),
            ("2026-12-16", "2026-12-16T05:00:00Z"),
        ] {
            assert_eq!(parse_iso(local, &bank_timezone()).unwrap().to_string(), utc);
        }
        for invalid in [
            "0001-01-01",
            "9999-12-31T23:59Z",
            "not a date",
            "2026-12-16T08:30:60",
        ] {
            assert!(parse_iso(invalid, &bank_timezone()).is_err(), "{invalid}");
        }
    }
}

#[cfg(test)]
mod isoformat_tests {
    use super::*;
    #[test]
    fn utc_isoformat_matches_python_microsecond_precision() {
        let whole: Timestamp = "2025-01-01T00:00:00Z".parse().unwrap();
        let fractional: Timestamp = "2025-01-01T00:00:00.1Z".parse().unwrap();
        assert_eq!(isoformat_utc(whole), "2025-01-01T00:00:00+00:00");
        assert_eq!(
            isoformat_utc(fractional),
            "2025-01-01T00:00:00.100000+00:00"
        );
    }

    #[test]
    fn zoned_isoformat_preserves_seconds_and_historical_offsets() {
        for zone in ["UTC", "America/New_York", "Asia/Kathmandu", "Europe/Paris"] {
            let timezone = TimeZone::get(zone).unwrap();
            for input in [
                "-000001-01-02T03:04:05Z",
                "1880-01-02T03:04:05.123456789Z",
                "1969-12-31T23:59:59.999999999Z",
                "2026-11-01T05:30:00.000000001Z",
                "2026-11-01T06:30:00.123456789Z",
            ] {
                let timestamp: Timestamp = input.parse().unwrap();
                let zoned = timestamp.to_zoned_datetime(timezone.clone());
                let format = if zoned.subsec_nanosecond() / 1000 == 0 {
                    "%Y-%m-%dT%H:%M:%S%:z"
                } else {
                    "%Y-%m-%dT%H:%M:%S%.6f%:z"
                };
                assert_eq!(
                    isoformat_zoned(timestamp, &timezone),
                    zoned.strftime(format).to_string(),
                    "{zone}: {input}"
                );
            }
        }
    }
}
