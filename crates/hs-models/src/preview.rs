/// A shared character budget, with one extra character to signal truncation.
pub(crate) struct Preview(usize);

impl Preview {
    pub(crate) fn new(limit: usize) -> Self {
        Self(limit.saturating_add(1))
    }

    pub(crate) fn take<'a>(&mut self, text: &'a str) -> &'a str {
        let mut chars = text.chars();
        while self.0 > 0 && chars.next().is_some() {
            self.0 -= 1;
        }
        &text[..text.len() - chars.as_str().len()]
    }

    pub(crate) fn next<'a>(&mut self, text: &'a str) -> Option<&'a str> {
        (self.0 > 0).then(|| self.take(text))
    }

    pub(crate) fn texts<'a>(&mut self, texts: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
        texts.map_while(|text| self.next(text)).collect()
    }
}

#[test]
fn preview_preserves_character_boundaries_and_stops_at_budget() {
    let mut preview = Preview::new(2);
    assert_eq!(preview.take("🌊"), "🌊");
    assert_eq!(preview.texts(["", "αβγ", "tail"].into_iter()), ["", "αβ"]);
    assert_eq!(preview.take("!"), "");
}
