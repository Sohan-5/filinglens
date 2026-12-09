//! Word-window chunker, byte-for-byte compatible with `filinglens.parsing.chunker.chunk_spans`
//! for ASCII input (the Python wrapper only calls it for ASCII text).
//!
//! A "word" is a maximal run of non-whitespace, using Python's `str.isspace` set for ASCII:
//! space, \t, \n, \x0b, \x0c, \r and \x1c-\x1f.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[inline]
fn is_py_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r' | 0x1c..=0x1f)
}

/// Returns (start, end) offsets of every word.
pub fn word_bounds(text: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(text.len() / 6);
    let mut i = 0;
    let n = text.len();
    while i < n {
        while i < n && is_py_space(text[i]) {
            i += 1;
        }
        if i >= n {
            break;
        }
        let s = i;
        while i < n && !is_py_space(text[i]) {
            i += 1;
        }
        out.push((s, i));
    }
    out
}

pub fn spans(text: &[u8], max_words: usize, overlap: usize) -> Result<Vec<(usize, usize)>, String> {
    if max_words == 0 || overlap >= max_words {
        return Err("need max_words > 0 and 0 <= overlap < max_words".into());
    }
    let words = word_bounds(text);
    let mut out = Vec::new();
    if words.is_empty() {
        return Ok(out);
    }
    let step = max_words - overlap;
    let mut i = 0;
    loop {
        let j = (i + max_words).min(words.len());
        out.push((words[i].0, words[j - 1].1));
        if j == words.len() {
            break;
        }
        i += step;
    }
    Ok(out)
}

/// chunk_spans(text, max_words, overlap) -> list[tuple[int, int]]
#[pyfunction]
fn chunk_spans(py: Python<'_>, text: &str, max_words: usize, overlap: usize) -> PyResult<Vec<(usize, usize)>> {
    let bytes = text.as_bytes();
    py.allow_threads(|| spans(bytes, max_words, overlap)).map_err(PyValueError::new_err)
}

#[pymodule]
fn filinglens_chunker(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(chunk_spans, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_overlap() {
        let t = b"w0 w1 w2 w3 w4 w5 w6";
        let s = spans(t, 3, 1).unwrap();
        let words: Vec<String> = s.iter().map(|&(a, b)| String::from_utf8_lossy(&t[a..b]).into()).collect();
        assert_eq!(words, vec!["w0 w1 w2", "w2 w3 w4", "w4 w5 w6"]);
    }

    #[test]
    fn empty_and_bad_args() {
        assert!(spans(b"   ", 3, 1).unwrap().is_empty());
        assert!(spans(b"a b", 2, 2).is_err());
    }
}
