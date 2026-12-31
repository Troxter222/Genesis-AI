import hashlib
import json
import re
import unittest

from tools.bench import make, score


class FrozenBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = score.load_tasks()

    def test_generator_reproduces_pinned_file(self):
        text = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in make.build())
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), score.PINNED)

    def test_ids_keys_and_choices_are_unique(self):
        self.assertEqual(len({i["id"] for i in self.items}), len(self.items))
        choice = [i for i in self.items if i["mode"] == "choice"]
        self.assertEqual(len({i["key"] for i in choice}), len(choice))
        for item in choice:
            self.assertEqual(len(set(item["choices"])), len(item["choices"]), item["id"])

    def test_excluded_keys_and_examples_stay_out(self):
        scored = {i["key"] for i in self.items}
        shots = {k for i in self.items for k in i.get("shots", [])}
        self.assertFalse(scored & make.EXCLUDED)
        self.assertFalse(shots & make.EXCLUDED)
        choice = {i["key"] for i in self.items if i["mode"] == "choice"}
        self.assertFalse(shots & choice)

    def test_no_sums_of_cubes(self):
        for item in self.items:
            self.assertNotRegex(item["prompt"].lower(), r"cube|³|\^3")

    def test_numeric_answers_are_correct(self):
        ops = {"+": int.__add__, "-": int.__sub__, "×": int.__mul__}
        for item in self.items:
            if item["mode"] != "choice":
                continue
            answer = item["choices"][0].strip().rstrip(".")
            if item["category"] == "arithmetic":
                a, op, b = re.match(r"(\d+)([-+×])(\d+)=", item["key"]).groups()
                self.assertEqual(int(answer), ops[op](int(a), int(b)), item["id"])
            elif item["category"] == "equations":
                p, sign, q, r = map(str, re.match(r"(\d+)x([-+])(\d+)=(\d+)", item["key"]).groups())
                x = int(answer)
                lhs = int(p) * x + (int(q) if sign == "+" else -int(q))
                self.assertEqual(lhs, int(r), item["id"])
            elif item["category"] == "sequences":
                self.assertEqual(item["key"].split(",")[-1], answer, item["id"])

    def test_generation_answers_match_choice_tasks(self):
        by_key = {i["key"]: i for i in self.items if i["mode"] == "choice"}
        for item in self.items:
            if item["mode"] == "generate":
                twin = by_key[item["key"]]
                self.assertEqual(item["answer"], twin["choices"][0].strip().rstrip("."))
                self.assertTrue(item["prompt"].endswith(twin["prompt"]))

    def test_logic_needs_not_half_the_time(self):
        logic = [i for i in self.items if i["category"] == "logic" and i["family"] != "disjunctive"]
        right = sum(" not " in i["choices"][0] for i in logic)
        self.assertEqual(2 * right, len(logic))


if __name__ == "__main__":
    unittest.main()
