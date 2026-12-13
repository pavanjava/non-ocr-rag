import argparse
import json
import re
import time
from pathlib import Path

from visual_rag_pipeline import VisualRagPipeline


class GoldenDatasetRunner:
    CITATION_PATTERN = re.compile(r"Page:\s*(\d+)")

    def __init__(self, pipeline: VisualRagPipeline):
        self.pipeline = pipeline

    @staticmethod
    def load(dataset_path: str | Path) -> list[dict]:
        with open(dataset_path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def run_one(self, record: dict) -> dict:
        started = time.perf_counter()
        result = {
            "question": record["question"],
            "expected_answer": record["answer"],
            "expected_pages": record["pages"],
        }
        try:
            response = self.pipeline.ask(record["question"])
            answer = response.answer or ""
            result["answer"] = answer
            result["retrieved"] = [
                {"doc_id": source.doc_id, "page": source.page_number, "score": source.score}
                for source in response.sources
            ]
            result["cited_pages"] = sorted({int(page) for page in self.CITATION_PATTERN.findall(answer)})
            result["error"] = None
        except Exception as error:
            result.update(answer=None, retrieved=[], cited_pages=[], error=str(error))
        result["latency_seconds"] = round(time.perf_counter() - started, 2)
        return result

    def run(self, dataset_path: str | Path, output_path: str | Path) -> None:
        records = self.load(dataset_path)
        with open(output_path, "w", encoding="utf-8") as handle:
            for index, record in enumerate(records, start=1):
                result = self.run_one(record)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                status = "error" if result["error"] else "ok"
                print(f"[{index}/{len(records)}] {status} {result['latency_seconds']}s  {record['question']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    GoldenDatasetRunner(VisualRagPipeline()).run(args.dataset, args.output)
    print(f"results written to {args.output}")