"""
Tests for stats extraction and normalization in hola.stats.
"""

from hola.stats import extract_stats
import unittest


class TestExtractStats(unittest.TestCase):
    def test_openai_usage(self):
        """Usage blocks resolve prompt, output, and cached tokens."""
        stats = extract_stats({
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 40},
            },
        })
        assert stats.prompt_tokens == 100
        assert stats.output_tokens == 20
        assert stats.cached_tokens == 40

    def test_llamacpp_timings_fallback(self):
        """Without usage, `timings.prompt_n` plus `cache_n` recovers
            the prompt total; ms durations divide by the divisor.
        """
        stats = extract_stats({
            "timings": {
                "prompt_n": 60, "cache_n": 40, "predicted_n": 12,
                "prompt_ms": 2000, "predicted_ms": 500,
            },
        }, 1000)
        assert stats.prompt_tokens == 100
        assert stats.cached_tokens == 40
        assert stats.output_tokens == 12
        assert stats.prompt_duration == 2.0
        assert stats.output_duration == 0.5

    def test_ollama_counts(self):
        """Ollama `prompt_eval_count` and `eval_count` resolve
            directly; nothing reports cached tokens.
        """
        stats = extract_stats({
            "prompt_eval_count": 100,
            "eval_count": 20,
            "prompt_eval_duration": 1_000_000,
            "eval_duration": 500_000,
        })
        assert stats.prompt_tokens == 100
        assert stats.output_tokens == 20
        assert stats.cached_tokens == 0
        assert stats.prompt_duration == 1_000_000
        assert stats.output_duration == 500_000

    def test_usage_wins_over_timings(self):
        """When both are present, usage totals win over timings."""
        stats = extract_stats({
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "timings": {"prompt_n": 30, "cache_n": 70, "predicted_n": 5},
        })
        assert stats.prompt_tokens == 100
        assert stats.output_tokens == 20

    def test_tps_fallback(self):
        """Without per-second timings, tps falls back to tokens over
            duration.
        """
        stats = extract_stats({
            "prompt_eval_count": 100,
            "prompt_eval_duration": 500_000,
        })
        assert stats.prompt_tps == 100 / 500_000
        assert stats.output_tps == 0.0


if __name__ == "__main__":
    unittest.main()
