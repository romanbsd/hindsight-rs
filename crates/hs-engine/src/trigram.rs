use std::collections::HashSet;

pub(crate) fn trigrams(name: &str) -> HashSet<[char; 3]> {
    name.split(|ch: char| !ch.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .flat_map(|word| {
            let padded: Vec<_> = [' ', ' ']
                .into_iter()
                .chain(word.chars())
                .chain([' '])
                .collect();
            padded
                .windows(3)
                .filter_map(|window| <[char; 3]>::try_from(window).ok())
                .collect::<Vec<_>>()
        })
        .collect()
}
