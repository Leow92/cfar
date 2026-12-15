"""Tests for cfar.dataset — schema validation and JSON loading."""

from __future__ import annotations

import json

import pytest

from cfar import DatasetRecord, ValidationError, load_dataset, validate_dataset


def raw_records(n: int = 3) -> list[dict[str, str]]:
    return [{"case": f"email number {i}", "label": "benign"} for i in range(n)]


class TestValidateDataset:
    def test_returns_typed_records(self):
        records = validate_dataset(raw_records())
        assert all(isinstance(r, DatasetRecord) for r in records)
        assert records[0].case == "email number 0"
        assert records[0].label == "benign"

    def test_passes_through_dataset_records(self):
        built = [DatasetRecord("a", "bill")]
        assert validate_dataset(built) == built

    def test_rejects_empty_dataset(self):
        with pytest.raises(ValidationError, match="at least one record"):
            validate_dataset([])

    def test_rejects_non_sequence(self):
        with pytest.raises(ValidationError, match="sequence of records"):
            validate_dataset(42)  # type: ignore[arg-type]

    def test_rejects_non_dict_record(self):
        with pytest.raises(ValidationError, match="record 1"):
            validate_dataset(raw_records(1) + ["not a record"])

    def test_rejects_missing_key(self):
        records = raw_records()
        del records[1]["label"]
        with pytest.raises(ValidationError, match="record 1"):
            validate_dataset(records)

    def test_rejects_extra_key(self):
        records = raw_records()
        records[2]["split"] = "nope"  # any third key is rejected
        with pytest.raises(ValidationError, match="record 2"):
            validate_dataset(records)

    def test_rejects_non_string_value(self):
        records = raw_records()
        records[0]["label"] = 7
        with pytest.raises(ValidationError, match="record 0.*'label'"):
            validate_dataset(records)

    def test_rejects_empty_or_whitespace_case(self):
        records = raw_records()
        records[1]["case"] = "   "
        with pytest.raises(ValidationError, match="record 1.*'case'"):
            validate_dataset(records)


class TestLoadDataset:
    def test_roundtrip(self, tmp_path):
        path = tmp_path / "dataset.json"
        path.write_text(json.dumps(raw_records(5)), encoding="utf-8")
        records = load_dataset(path)
        assert len(records) == 5
        assert records[3].case == "email number 3"

    def test_missing_file(self, tmp_path):
        with pytest.raises(ValidationError, match="cannot read dataset file"):
            load_dataset(tmp_path / "missing.json")

    def test_invalid_json(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ValidationError, match="not valid JSON"):
            load_dataset(path)

    def test_rejects_non_array_payload(self, tmp_path):
        path = tmp_path / "object.json"
        path.write_text(json.dumps({"case": "x", "label": "y"}),
                        encoding="utf-8")
        with pytest.raises(ValidationError, match="JSON array"):
            load_dataset(path)

    def test_rejects_malformed_record_in_file(self, tmp_path):
        path = tmp_path / "bad_record.json"
        path.write_text(json.dumps([{"case": "x", "label": "y", "split": "z"}]),
                        encoding="utf-8")
        with pytest.raises(ValidationError, match="record 0"):
            load_dataset(path)
