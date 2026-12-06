
from functools import lru_cache

from guardrails.validator_base import FailResult
from guardrails_ai.detect_pii import DetectPII
from guardrails_ai.detect_jailbreak import DetectJailbreak


class InputGuardError(Exception):
    pass


class CompatibleDetectJailbreak(DetectJailbreak):

    def _predict_and_remap(
        self,
        model,
        prompts,
        label_field,
        score_field,
        safe_case,
        fail_case
    ):
        predictions = model(prompts)
        scores = []

        for prediction in predictions:
            label = str(prediction[label_field])
            score = float(prediction[score_field])

            if label not in {str(safe_case), str(fail_case)}:
                raise RuntimeError("Unexpected jailbreak classifier label")

            if not 0.0 <= score <= 1.0:
                raise RuntimeError("Invalid jailbreak classifier score")

            is_safe = label == str(safe_case)

            new_score = (
                0.5 - (score * 0.5)
                if is_safe
                else 0.5 + (score * 0.5)
            )

            scores.append(new_score)

        return scores


@lru_cache(maxsize=1)
def get_validators():
    return (
        DetectPII(pii_entities="pii"),
        CompatibleDetectJailbreak(threshold=0.81, device="cpu")
    )


def validate_input(question: str):
    pii_validator, jailbreak_validator = get_validators()

    try:
        pii_result = pii_validator.validate(question, {})

        if isinstance(pii_result, FailResult):
            raise InputGuardError(
                "Input contains personally identifiable information."
            )

        jailbreak_result = jailbreak_validator.validate(question)

        if isinstance(jailbreak_result, FailResult):
            raise InputGuardError(
                "Potential prompt injection or jailbreak detected."
            )

    except InputGuardError:
        raise

    except Exception as e:
        raise RuntimeError("Input validation failed") from e

    return question
