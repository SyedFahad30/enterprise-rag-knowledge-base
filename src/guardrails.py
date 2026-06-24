"""
guardrails.py - PII detection only
Topic guardrail disabled to allow all Ericsson RAN questions
"""

import os
import logging
from dataclasses import dataclass
from enum import Enum

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

pii_analyzer   = AnalyzerEngine()
pii_anonymizer = AnonymizerEngine()

PII_ENTITIES = [
    "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD",
    "US_SSN", "PERSON", "LOCATION", "IP_ADDRESS",
]


class GuardrailStatus(Enum):
    PASS    = "pass"
    BLOCKED = "blocked"


@dataclass
class GuardrailResult:
    status:        GuardrailStatus
    reason:        str = ""
    cleaned_input: str = ""


def check_pii(text: str, language: str = "en") -> tuple:
    results = pii_analyzer.analyze(text=text, entities=PII_ENTITIES, language=language)
    if not results:
        return False, text
    anonymized = pii_anonymizer.anonymize(text=text, analyzer_results=results)
    log.info(f"PII detected: {[r.entity_type for r in results]}")
    return True, anonymized.text


def check_topic(question: str) -> tuple:
    return True, "ON_TOPIC"


def scrub_output_pii(answer: str) -> str:
    has_pii, cleaned = check_pii(answer)
    if has_pii:
        log.warning("PII in output - anonymizing")
    return cleaned


def run_input_guardrails(question: str) -> GuardrailResult:
    cleaned_input = question
    has_pii, anonymized = check_pii(question)
    if has_pii:
        log.info("Input PII anonymized")
        cleaned_input = anonymized
    return GuardrailResult(
        status=GuardrailStatus.PASS,
        cleaned_input=cleaned_input,
    )


def run_output_guardrails(answer: str) -> str:
    return scrub_output_pii(answer)
