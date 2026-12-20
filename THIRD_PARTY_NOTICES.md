# Third-party notices

Parts of `crates/seforim-text` are ported from `otzaria_search_engine` (version 7.6.2), which is
licensed under the MIT License below:

- `src/normalize.rs`, from `rust/src/hebrew_query.rs`
- `src/inline_notes.rs`, from `rust/src/inline_notes.rs`
- `src/source.rs`, from `rust/src/line_source.rs`

So is `tools/host-sim/src/lib.rs`, the reading half of `rust/src/line_source.rs`, and the clause
rules in `crates/api/src/highlight.rs`, from `rust/src/semantic_highlight.rs`.

```
MIT License

Copyright (c) 2026 otzaria

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
