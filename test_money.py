import re
import unittest

from amounts import amount
from signals import signals
from words import WORDS, word_amount


class TestSignals(unittest.TestCase):
    def check_flag(self, messages, i, price, flag, expected=True):
        start = messages[i]["text"].index(price)
        result = signals(messages, i, start, start + len(price), "auto")
        self.assertIs(result[flag], expected)

    def test_budget(self):
        messages = [{"text": "Мой бюджет 500000 рублей", "side": False}]
        self.check_flag(messages, 0, "500000", "budget")

    def test_delivery(self):
        messages = [{"text": "Доставка 2500 рублей", "side": True}]
        self.check_flag(messages, 0, "2500", "delivery")

    def test_reply_reject(self):
        messages = [
            {"text": "Предлагаю 450000", "side": False},
            {"text": "Мало", "side": True},
        ]
        self.check_flag(messages, 0, "450000", "reply_reject")

    def test_dimension(self):
        messages = [{"text": "Размер 1200x800 мм", "side": True}]
        self.check_flag(messages, 0, "1200", "dimension")

    def test_repeated_buyer_price(self):
        messages = [
            {"text": "Дам 350000", "side": False},
            {"text": "Хочу 400000", "side": True},
            {"text": "Могу предложить 350000", "side": False},
        ]
        self.check_flag(messages, 2, "350000", "repeated")
        self.check_flag(messages, 0, "350000", "repeated", False)


class TestAmounts(unittest.TestCase):
    def check_words(self, text, expected):
        match = re.search(WORDS, text, re.I)
        self.assertIsNotNone(match)
        self.assertEqual(word_amount(match.group()), expected)

    def test_one_and_half_million(self):
        self.check_words("Полтора миллиона", 1_500_000)

    def test_five_hundred_thousand(self):
        self.check_words("пятьсот тысяч рублей", 500_000)

    def test_decimal_million(self):
        self.assertEqual(amount("2,5 млн"), 2_500_000)


if __name__ == "__main__":
    unittest.main()