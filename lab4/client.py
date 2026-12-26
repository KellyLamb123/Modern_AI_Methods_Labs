import json
from statistics import mean
from time import perf_counter

import requests


BASE_URL = "http://127.0.0.1:8000"

TEXTS = [
    (
        "The film combines a moving story with excellent acting "
        "and beautiful music."
    ),
    (
        "The film wastes an interesting idea on boring scenes "
        "and terrible dialogue."
    ),
    (
        "I expected a weak story, but the thoughtful ending "
        "made the film worthwhile."
    ),
]


def main():
    http_times = []
    inference_times = []

    with requests.Session() as session:
        health_response = session.get(
            f"{BASE_URL}/health",
            timeout=30,
        )
        health_response.raise_for_status()

        health = health_response.json()
        if not health.get("model_loaded"):
            raise RuntimeError("Модель не загружена.")

        print("HEALTH:", health)

        for index, text in enumerate(TEXTS, start=1):
            started = perf_counter()

            response = session.post(
                f"{BASE_URL}/predict",
                json={"text": text},
                timeout=30,
            )

            elapsed_ms = (perf_counter() - started) * 1000

            response.raise_for_status()
            result = response.json()

            http_times.append(elapsed_ms)
            inference_times.append(result["inference_ms"])

            print(f"\nREQUEST {index} | HTTP {response.status_code}")
            print(json.dumps(result, ensure_ascii=False))
            print(f"HTTP latency: {elapsed_ms:.3f} ms")

    print(f"\nRequests: {len(http_times)}")
    print(f"Mean HTTP latency: {mean(http_times):.3f} ms")
    print(f"Mean inference time: {mean(inference_times):.3f} ms")
    print("CLIENT_OK")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, RuntimeError) as error:
        raise SystemExit(f"Ошибка клиента: {error}") from error