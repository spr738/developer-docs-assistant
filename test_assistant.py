import unittest
from assistant import Assistant, cosine


class AssistantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = Assistant()

    def test_retrieval(self):
        self.assertEqual(self.app.retrieve("dead letter retries", 1)[0][0], "jobs.md")
        self.assertEqual(self.app.retrieve("stock reservation expires", 1)[0][0], "inventory.md")

    def test_cache_and_sources(self):
        first = self.app.answer("How do retries work?")
        second = self.app.answer("How do retries work?")
        self.assertTrue(second["cache_hit"])
        self.assertEqual(first["sources"], second["sources"])

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            self.app.answer("???")

    def test_zero_vector(self):
        self.assertEqual(cosine([0], [1]), 0)


if __name__ == "__main__":
    unittest.main()
