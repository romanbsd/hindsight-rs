//! Calendar resolution for the text2date 0.1.3 meaning-code vocabulary.

use std::{collections::BTreeMap, sync::OnceLock};

use jiff::{
    Span,
    civil::{Date, Weekday},
};

use super::DateRange;

const MONTHS: [&str; 12] = [
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
];
const WEEKDAYS: [&str; 7] = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];
const QUARTERS: [&str; 4] = ["q1", "q2", "q3", "q4"];
const SEASONS: [&str; 4] = ["spring", "summer", "autumn", "winter"];
const UNITS: [&str; 5] = ["day", "week", "month", "quarter", "year"];
type SpanDates = (Date, Date);
type HolidayTable = BTreeMap<String, BTreeMap<i16, [Date; 2]>>;

pub(super) fn resolve(code: &str, today: Date, timezone: &str) -> Vec<DateRange> {
    if code.trim() == "none" {
        return Vec::new();
    }
    let reader = Calendar {
        today,
        south: include_str!("southern_zones.txt")
            .lines()
            .any(|zone| zone == timezone),
    };
    code.split(';')
        .map(|segment| {
            let tokens: Vec<_> = segment.split_whitespace().collect();
            reader.range(&tokens)
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

struct Calendar {
    today: Date,
    south: bool,
}

impl Calendar {
    fn range(&self, words: &[&str]) -> Option<DateRange> {
        if let Some(i) = words.iter().position(|&word| word == "..") {
            let (left, tail) = words.split_at(i);
            let right = &tail[1..];
            let mut start = if left.is_empty() {
                None
            } else {
                Some(self.period(left)?.0)
            };
            let end = if right.is_empty() {
                None
            } else {
                Some(self.period(right)?.1)
            };
            if start.zip(end).is_some_and(|(a, b)| a > b)
                && let [selector] = left
                && is_selector(selector)
            {
                start = Some(self.cycle(selector, -1)?.0);
            }
            if (start.is_none() && end.is_none()) || start.zip(end).is_some_and(|(a, b)| a > b) {
                return None;
            }
            return Some(DateRange { start, end });
        }
        match words {
            ["before", tail @ ..] => Some(DateRange {
                start: None,
                end: Some(self.period(tail)?.0.yesterday().ok()?),
            }),
            ["after", tail @ ..] => Some(DateRange {
                start: Some(self.period(tail)?.1.tomorrow().ok()?),
                end: None,
            }),
            [direction @ ("last" | "next"), count, unit] => {
                let count = if count.starts_with(['+', '-']) {
                    return None;
                } else {
                    number(count)?
                };
                let offset = if *direction == "last" { -count } else { count };
                let date = shift(self.today, unit, offset)?;
                Some(closed((self.today.min(date), self.today.max(date))))
            }
            _ => {
                if let Some((from, to)) = fuzzy(words) {
                    let start = if let Some(from) = from {
                        Some(add_days(self.today, -from)?)
                    } else {
                        None
                    };
                    Some(DateRange {
                        start,
                        end: Some(add_days(self.today, -to)?),
                    })
                } else {
                    Some(closed(self.period(words)?))
                }
            }
        }
    }

    fn period(&self, words: &[&str]) -> Option<SpanDates> {
        match words {
            [
                modifier @ ("early" | "mid" | "late" | "h1" | "h2" | "around"),
                tail @ ..,
            ] => modify(modifier, self.base(tail)?),
            _ => self.base(words),
        }
    }

    fn base(&self, words: &[&str]) -> Option<SpanDates> {
        match words {
            ["now"] => Some((self.today, self.today)),
            [unit, count] if UNITS.contains(unit) => unit_span(self.today, unit, number(count)?),
            [only] => self.absolute(only),
            [selector, count] if is_selector(selector) => self.cycle(selector, number(count)?),
            ["month", count, "day", day] => {
                let first = unit_span(self.today, "month", number(count)?)?.0;
                let d = date(
                    i32::from(first.year()),
                    i32::from(first.month()),
                    digits(day, 1, 2)?,
                )?;
                Some((d, d))
            }
            [unit @ ("year" | "week"), count, selector] => {
                self.within(unit_span(self.today, unit, number(count)?)?, unit, selector)
            }
            [year, selector] if digits(year, 4, 4).is_some() => {
                self.within(self.absolute(year)?, "year", selector)
            }
            _ => None,
        }
    }

    fn absolute(&self, word: &str) -> Option<SpanDates> {
        if is_selector(word) {
            return self.cycle(word, 0);
        }
        if let Some(decade) = word.strip_suffix("0s") {
            let year = digits(decade, 3, 3)? * 10;
            return Some((date(year, 1, 1)?, date(year + 9, 12, 31)?));
        }
        let parts: Vec<_> = word.split('-').collect();
        if let ["*", month, day] = parts.as_slice() {
            let month = digits(month, 2, 2)?;
            let day = digits(day, 2, 2)?;
            let year = i32::from(self.today.year());
            return (year - 8..=year).rev().find_map(|year| {
                date(year, month, day)
                    .filter(|&d| d <= self.today)
                    .map(|d| (d, d))
            });
        }
        match parts.as_slice() {
            [year] => {
                let year = digits(year, 4, 4)?;
                Some((date(year, 1, 1)?, date(year, 12, 31)?))
            }
            [year, month] => month_span(digits(year, 4, 4)?, digits(month, 2, 2)?),
            [year, month, day] => {
                let d = date(
                    digits(year, 4, 4)?,
                    digits(month, 2, 2)?,
                    digits(day, 2, 2)?,
                )?;
                Some((d, d))
            }
            _ => None,
        }
    }

    fn cycle(&self, selector: &str, count: i32) -> Option<SpanDates> {
        let weekday = i32::from(self.today.weekday().to_monday_zero_offset());
        if let Some(index) = position(&WEEKDAYS, selector) {
            let back = (weekday - index - 1).rem_euclid(7) + 1;
            let d = add_days(self.today, count * 7 - back)?;
            return Some((d, d));
        }
        if selector == "weekend" {
            let start = add_days(
                self.today,
                5 - weekday + (count - i32::from(weekday < 5)) * 7,
            )?;
            return Some((start, start.tomorrow().ok()?));
        }
        let mut year = i32::from(self.today.year());
        if self.in_year(selector, year)?.0 > self.today {
            year -= 1;
        }
        self.in_year(selector, year + count)
    }

    fn within(&self, span: SpanDates, unit: &str, selector: &str) -> Option<SpanDates> {
        let year = i32::from(span.0.year());
        if unit == "year" {
            let parts = selector.split('-').collect::<Vec<_>>();
            let (month, day) = match parts.as_slice() {
                ["now"] => (i32::from(self.today.month()), i32::from(self.today.day())),
                ["*", month, day] => (digits(month, 2, 2)?, digits(day, 2, 2)?),
                _ => return self.in_year(selector, year),
            };
            let d = date(year, month, day).or_else(|| {
                (month == 2 && day == 29)
                    .then(|| date(year, 2, 28))
                    .flatten()
            })?;
            return Some((d, d));
        }
        if selector == "weekend" {
            Some((add_days(span.0, 5)?, span.1))
        } else {
            let date = add_days(span.0, position(&WEEKDAYS, selector)?)?;
            Some((date, date))
        }
    }

    fn in_year(&self, selector: &str, year: i32) -> Option<SpanDates> {
        if let Some(month) = position(&MONTHS, selector) {
            return month_span(year, month + 1);
        }
        if let Some(quarter) = position(&QUARTERS, selector) {
            return months_from(year, quarter * 3 + 1, 3);
        }
        if let Some(season) = position(&SEASONS, selector) {
            let month = (season * 3 + 2 + i32::from(self.south) * 6).rem_euclid(12) + 1;
            return months_from(year, month, 3);
        }
        match selector {
            "easter" => {
                let sunday = easter(year)?;
                Some((add_days(sunday, -2)?, sunday.tomorrow().ok()?))
            }
            "thanksgiving" => {
                let thursday = date(year, 11, 1)?
                    .nth_weekday_of_month(4, Weekday::Thursday)
                    .ok()?;
                Some((thursday, thursday))
            }
            _ => {
                let &[start, end] = holidays()?.get(selector)?.get(&i16::try_from(year).ok()?)?;
                Some((start, end))
            }
        }
    }
}

fn closed((start, end): SpanDates) -> DateRange {
    DateRange {
        start: Some(start),
        end: Some(end),
    }
}

fn holidays() -> Option<&'static HolidayTable> {
    static HOLIDAYS: OnceLock<Option<HolidayTable>> = OnceLock::new();
    HOLIDAYS
        .get_or_init(|| serde_json::from_str(include_str!("holidays.json")).ok())
        .as_ref()
}

fn is_selector(word: &str) -> bool {
    MONTHS.contains(&word)
        || WEEKDAYS.contains(&word)
        || QUARTERS.contains(&word)
        || SEASONS.contains(&word)
        || matches!(word, "weekend" | "easter" | "thanksgiving")
        || holidays().is_some_and(|table| table.contains_key(word))
}

fn position(words: &[&str], word: &str) -> Option<i32> {
    i32::try_from(words.iter().position(|&item| item == word)?).ok()
}

fn date(year: i32, month: i32, day: i32) -> Option<Date> {
    if year < 1 {
        return None;
    }
    Date::new(
        i16::try_from(year).ok()?,
        i8::try_from(month).ok()?,
        i8::try_from(day).ok()?,
    )
    .ok()
}

fn digits(raw: &str, min: usize, max: usize) -> Option<i32> {
    ((min..=max).contains(&raw.len()) && raw.bytes().all(|b| b.is_ascii_digit()))
        .then(|| raw.parse().ok())
        .flatten()
}

fn number(raw: &str) -> Option<i32> {
    let unsigned = raw.strip_prefix(['-', '+']).unwrap_or(raw);
    let number = digits(unsigned, 1, 5)?;
    (number <= 10_000).then_some(if raw.starts_with('-') {
        -number
    } else {
        number
    })
}

fn month_span(year: i32, month: i32) -> Option<SpanDates> {
    let start = date(year, month, 1)?;
    Some((start, start.last_of_month()))
}

fn months_from(year: i32, month: i32, n: i32) -> Option<SpanDates> {
    let start = date(year, month, 1)?;
    let last = start.checked_add(Span::new().months(n - 1)).ok()?;
    Some((start, last.last_of_month()))
}

fn add_days(date: Date, days: i32) -> Option<Date> {
    date.checked_add(Span::new().days(days))
        .ok()
        .filter(|date| date.year() > 0)
}

fn unit_months(unit: &str) -> Option<i32> {
    match unit {
        "month" => Some(1),
        "quarter" => Some(3),
        "year" => Some(12),
        _ => None,
    }
}

fn shift(today: Date, unit: &str, n: i32) -> Option<Date> {
    match unit {
        "day" => add_days(today, n),
        "week" => add_days(today, n * 7),
        _ => today
            .checked_add(Span::new().months(unit_months(unit)? * n))
            .ok()
            .filter(|date| date.year() > 0),
    }
}

fn unit_span(today: Date, unit: &str, n: i32) -> Option<SpanDates> {
    match unit {
        "day" => {
            let day = add_days(today, n)?;
            Some((day, day))
        }
        "week" => {
            let first = add_days(
                today,
                n * 7 - i32::from(today.weekday().to_monday_zero_offset()),
            )?;
            Some((first, add_days(first, 6)?))
        }
        _ => {
            let months = unit_months(unit)?;
            let month = (i32::from(today.month()) - 1) / months * months + 1;
            let start = shift(date(i32::from(today.year()), month, 1)?, unit, n)?;
            months_from(i32::from(start.year()), i32::from(start.month()), months)
        }
    }
}

fn modify(modifier: &str, (start, end): SpanDates) -> Option<SpanDates> {
    let days = start.until(end).ok()?.get_days() + 1;
    if modifier == "around" {
        let pad = (days / 2).max(3);
        return Some((add_days(start, -pad)?, add_days(end, pad)?));
    }
    let (parts, pick) = match modifier {
        "early" => (3, 0),
        "mid" => (3, 1),
        "late" => (3, 2),
        "h1" => (2, 0),
        "h2" => (2, 1),
        _ => return None,
    };
    if start.day() == 1 && end == end.last_of_month() {
        let months = (i32::from(end.year()) - i32::from(start.year())) * 12
            + i32::from(end.month())
            - i32::from(start.month())
            + 1;
        if months % parts == 0 {
            let size = months / parts;
            let first = shift(start, "month", size * pick)?;
            return months_from(i32::from(first.year()), i32::from(first.month()), size);
        }
    }
    let size = (days + parts - 1) / parts;
    let first = add_days(start, size * pick)?;
    Some((first, end.min(add_days(first, size - 1)?)))
}

fn fuzzy(words: &[&str]) -> Option<(Option<i32>, i32)> {
    Some(match words {
        ["couple", "day"] => (Some(3), 1),
        ["few", "day"] => (Some(5), 2),
        ["couple", "week"] => (Some(21), 7),
        ["few", "week"] => (Some(35), 14),
        ["couple", "month"] => (Some(90), 30),
        ["few", "month"] => (Some(150), 60),
        ["couple", "year"] => (Some(1095), 365),
        ["few", "year"] => (Some(1825), 730),
        ["recent"] => (Some(30), 0),
        ["otherday"] => (Some(7), 1),
        ["while"] => (Some(180), 30),
        ["longago"] => (None, 365),
        _ => return None,
    })
}

fn easter(year: i32) -> Option<Date> {
    let golden_number = year % 19;
    let century = year / 100;
    let year_in_century = year % 100;
    let lunar_correction = (century - (century + 8) / 25 + 1) / 3;
    let epact = (19 * golden_number + century - century / 4 - lunar_correction + 15) % 30;
    let weekday =
        (32 + 2 * (century % 4) + 2 * (year_in_century / 4) - epact - year_in_century % 4) % 7;
    let offset = epact + weekday - 7 * ((golden_number + 11 * epact + 22 * weekday) / 451) + 114;
    date(year, offset / 31, offset % 31 + 1)
}
