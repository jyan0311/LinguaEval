import unittest

from lingua_eval import evaluate


class EvaluateTests(unittest.TestCase):
    def test_reports_overall_and_per_language_accuracy(self):
        result = evaluate(
            [
                {
                    "expected_answer": "bonjour",
                    "predicted_answer": "bonjour",
                    "expected_language": "fr",
                    "predicted_language": "FR",
                },
                {
                    "expected_answer": "hello",
                    "predicted_answer": "hello",
                    "expected_language": "en",
                    "predicted_language": "es",
                },
                {
                    "expected_answer": "你好",
                    "predicted_answer": "你好",
                    "expected_language": "zh_CN",
                    "predicted_language": "zh-cn",
                },
            ]
        )

        self.assertEqual(result.overall.total, 3)
        self.assertEqual(result.overall.correct_answers, 3)
        self.assertEqual(result.overall.correct_languages, 2)
        self.assertEqual(result.overall.jointly_correct, 2)
        self.assertAlmostEqual(result.overall.answer_accuracy, 1.0)
        self.assertAlmostEqual(result.overall.language_accuracy, 2 / 3)
        self.assertAlmostEqual(result.overall.joint_accuracy, 2 / 3)
        self.assertEqual(result.by_language["en"].correct_answers, 1)
        self.assertEqual(result.by_language["en"].jointly_correct, 0)
        self.assertEqual(result.by_language["zh-cn"].jointly_correct, 1)

    def test_empty_input_has_zero_metrics(self):
        result = evaluate([])

        self.assertEqual(result.overall.total, 0)
        self.assertEqual(result.overall.answer_accuracy, 0.0)
        self.assertEqual(result.overall.language_accuracy, 0.0)
        self.assertEqual(result.overall.joint_accuracy, 0.0)
        self.assertEqual(result.by_language, {})

    def test_missing_fields_raise_a_useful_error(self):
        with self.assertRaisesRegex(ValueError, "record 0.*expected_language"):
            evaluate([{"expected_answer": "a", "predicted_answer": "a"}])

    def test_empty_language_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "expected_language"):
            evaluate(
                [
                    {
                        "expected_answer": "a",
                        "predicted_answer": "a",
                        "expected_language": " ",
                        "predicted_language": "en",
                    }
                ]
            )


if __name__ == "__main__":
    unittest.main()
