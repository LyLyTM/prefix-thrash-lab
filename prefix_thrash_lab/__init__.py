"""Toy simulation of prefix-cache thrashing (arXiv:2612.29390)."""

from .core import (Params, Result, all_hit_service, all_miss_capacity,
                   all_miss_service, context_len, oracle_cap, simulate)

__all__ = ["Params", "Result", "all_hit_service", "all_miss_capacity",
           "all_miss_service", "context_len", "oracle_cap", "simulate"]
