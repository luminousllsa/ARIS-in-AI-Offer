"""Regression checks for tutorial math and Markdown rendering.

Run from the repository root: python3 -m unittest discover -s tools -p 'test_*.py'
"""
import unittest
import tempfile
from pathlib import Path

from render_html import main, parse_blocks, render_inline, render_list, _render_blocks


class TutorialRenderingTests(unittest.TestCase):
    def test_complexity_includes_operator_and_parentheses(self):
        self.assertEqual(
            render_inline(r"时间 $O(n\log n)$，空间 $O(1)$"),
            r"时间 $O(n\log n)$，空间 $O(1)$",
        )

    def test_math_comparisons_do_not_become_html(self):
        rendered = render_inline(r"$x_{<t} < y_t$ 与 $a & b$")
        self.assertEqual(rendered, r"$x_{&lt;t} &lt; y_t$ 与 $a &amp; b$")

    def test_mathjax_delimiters_preserve_subscripts_and_escaping(self):
        self.assertEqual(
            render_inline(r"\(D_{i-1}+a_i < D_i\)"),
            r"\(D_{i-1}+a_i &lt; D_i\)",
        )
        self.assertEqual(
            render_inline(r"\[x_i < y_i\]"), r"\[x_i &lt; y_i\]"
        )

    def test_escaped_punctuation_stays_literal(self):
        self.assertEqual(
            render_inline(r"1\. 前缀和 \+ 哈希，0\-1，left\_max，\*非斜体\*"),
            "1. 前缀和 + 哈希，0-1，left_max，*非斜体*",
        )
        self.assertEqual(render_inline(r"\<script\>"), "&lt;script&gt;")

    def test_code_is_not_processed_as_math_or_markdown(self):
        self.assertEqual(
            render_inline(r"`nums[i] < nums[i+1]` 与 `\(n\)`"),
            r"<code>nums[i] &lt; nums[i+1]</code> 与 <code>\(n\)</code>",
        )

    def test_escaped_url_scheme_and_quotes_are_safe(self):
        self.assertIn('href="#blocked-unsafe-url"', render_inline(r"[x](javascript\:alert)"))
        self.assertIn('src="#blocked-unsafe-url"', render_inline(r"![x](data\:text/html)"))
        rendered = render_inline(r'[x](https://example.com/a\"b)')
        self.assertIn('href="https://example.com/a&quot;b"', rendered)
        self.assertEqual(render_inline('[x](https://example.com?a=1&b=2)'),
                         '<a href="https://example.com?a=1&amp;b=2">x</a>')

    def test_task_markers_preserve_checked_state(self):
        rendered = render_list(False, ["[ ] **未学**", "[x] 已学", "普通条目"])
        self.assertEqual(rendered.count('class="task-list-item"'), 2)
        self.assertIn('aria-label="未完成">☐</span> <strong>未学</strong>', rendered)
        self.assertIn('aria-label="已完成">☑</span> 已学', rendered)
        self.assertIn("<li>普通条目</li>", rendered)
        self.assertNotIn("<input", rendered)

    def test_nested_list_and_code_survive(self):
        source = "- [ ] 题目\n  - 保持不变量\n\n  ```python\n  dp[i] = dp[i-1] + 1\n  ```"
        rendered, _ = _render_blocks(parse_blocks(source.splitlines()), False)
        self.assertIn("<li>保持不变量</li>", rendered)
        self.assertIn('<code class="language-python">dp[i] = dp[i-1] + 1</code>', rendered)

    def test_document_title_is_shown_once(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "guide.md"
            output = source.with_suffix(".html")
            source.write_text("# 学习指南\n\n## 第一节\n\n正文\n")
            self.assertEqual(main([str(source), "--offline"]), 0)
            self.assertEqual(output.read_text().count("<h1"), 1)
            self.assertIn('id="学习指南"', output.read_text())
            self.assertIn("正文", output.read_text())


if __name__ == "__main__":
    unittest.main()
