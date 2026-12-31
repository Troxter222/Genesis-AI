import unittest

from tools.corpus.clean import extract, paragraphs, reason


def clean(text, profile="v0.2"):
    out = []
    for chunk in paragraphs(text, True, profile):
        raw = " ".join(chunk.split())
        if raw and not reason(raw, profile):
            out.append(extract(raw, True, profile))
    return [s for s in out if s]


class TexNormalisation(unittest.TestCase):
    def test_display_rows_become_inline_formulas(self):
        text = "Adding the two equations term by term, we obtain \\begin{align*} a &= b + c \\\\ d &= e. \\end{align*}"
        self.assertEqual(clean(text), ["Adding the two equations term by term, we obtain $a = b + c$ $d = e.$"])

    def test_index_lines_do_not_swallow_the_next_words(self):
        text = "The property of the number~$9$ admits\n\\index{Nine!property}%\nof generalisation, as we show.\n"
        self.assertEqual(clean(text), ["The property of the number $9$ admits of generalisation, as we show."])

    def test_comment_lines_do_not_split_paragraphs(self):
        text = "The first half of a sentence\n% an editor's comment\ncontinues here without a break.\n"
        self.assertEqual(clean(text), ["The first half of a sentence continues here without a break."])

    def test_nested_emphasis_and_corrections(self):
        text = "We call \\emph{the root of \\textit{an} equation} any \\DPtypo{nmber}{number} that satisfies it."
        self.assertEqual(clean(text), ["We call the root of an equation any number that satisfies it."])

    def test_escaped_ampersand_survives(self):
        text = "The tables of Smith \\& Sons were reissued in the following year."
        self.assertEqual(clean(text), ["The tables of Smith & Sons were reissued in the following year."])

    def test_unknown_macros_still_reject_the_paragraph(self):
        text = "The squares in \\Fig{3} show the construction of the required line."
        self.assertEqual(clean(text), [])

    def test_figures_are_dropped_with_their_captions(self):
        text = "\\begin{figure}\\caption{A circle}\\end{figure}\nA circle is a plane figure bounded by one line."
        self.assertEqual(clean(text), ["A circle is a plane figure bounded by one line."])

    def test_theorem_environments_are_named(self):
        text = "\\begin{Theorem}[Euclid] There are infinitely many primes.\\end{Theorem}"
        self.assertEqual(clean(text), ["Theorem (Euclid). There are infinitely many primes."])

    def test_footnote_command_is_not_an_editorial_note(self):
        text = "The method is due to Euler.\\footnote{See his Algebra.} It is still in use today."
        self.assertEqual(clean(text), ["The method is due to Euler. It is still in use today."])
        self.assertEqual(clean(text, "v0.1"), [])

    def test_leakage_rules_see_the_raw_paragraph(self):
        text = "The \\emph{method of least squares} gives the most probable value of the unknown."
        self.assertEqual(clean(text), [])

    def test_held_out_rules_apply_inside_displays(self):
        text = "Hence \\begin{equation*} 1 + 8 + 27 = 36. \\end{equation*}"
        self.assertEqual(clean(text), [])


if __name__ == "__main__":
    unittest.main()
