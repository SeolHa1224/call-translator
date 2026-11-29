"""ReazonSpeech v2 tiny 받기·읽기.

이용 조건: Hugging Face 데이터셋 페이지(reazon-research/reazonspeech)에서 약관에 동의해야 한다
(일본 저작권법 제30조의4, 정보 분석 목적). 파일 위치는 공식 로딩 스크립트에 적힌 주소를 그대로 쓴다.
"""
import shutil
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import NamedTuple

import numpy as np

BASE_URL = "https://corpus.reazon-research.org/reazonspeech-v2/"
FILES = {"tiny.tsv": "tsv/tiny.tsv", "000.tar": "data/000.tar"}  # 약 0.5MB + 605MB
ACCESS_HELP = ("ReazonSpeech 서버가 다운로드를 거부했습니다. huggingface.co/datasets/reazon-research/reazonspeech에서 "
               "약관과 파일 위치(reazonspeech.py)가 바뀌지 않았는지 확인하세요.")


class Utt(NamedTuple):
    name: str
    audio: np.ndarray  # float32, 16kHz, mono
    text: str


class DataAccessError(RuntimeError):
    pass


def download_tiny(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for local, remote in FILES.items():
        dest = data_dir / local
        if dest.exists():
            continue
        part = dest.with_suffix(dest.suffix + ".part")  # 중간에 끊겨도 반쪽 파일을 완성본으로 착각하지 않게
        try:
            with urllib.request.urlopen(BASE_URL + remote, timeout=60) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise DataAccessError(ACCESS_HELP) from e
            raise
        part.replace(dest)
    audio_dir = data_dir / "audio"
    if not audio_dir.exists():
        with tarfile.open(data_dir / "000.tar") as t:
            t.extractall(audio_dir.with_name("audio.part"), filter="data")  # 경로 탈출 막기
        audio_dir.with_name("audio.part").replace(audio_dir)


def read_index(data_dir: Path) -> list[tuple[str, str]]:
    """(파일 이름, 정답 문장), 이름순. 이름이 해시라 방송 순서와는 무관."""
    if not (data_dir / "tiny.tsv").exists():
        download_tiny(data_dir)
    rows = []
    for line in (data_dir / "tiny.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip():
            name, text = line.split("\t", 1)
            rows.append((name, text))
    return sorted(rows)


def _decode(path: Path) -> np.ndarray:
    import av  # faster_whisper.decode_audio는 이 환경의 PyAV 버전과 안 맞아서 직접 디코딩
    out = []
    with av.open(str(path)) as f:
        rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
        for frame in f.decode(audio=0):
            out += [r.to_ndarray().reshape(-1) for r in rs.resample(frame)]
        out += [r.to_ndarray().reshape(-1) for r in rs.resample(None)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def load_tiny(data_dir: Path, names: list[str]) -> list[Utt]:
    """요청한 문장만 디코딩한다(8.5시간 전체를 올리면 메모리 약 2GB)."""
    texts = dict(read_index(data_dir))
    if not (data_dir / "audio").exists():
        download_tiny(data_dir)
    return [Utt(n, _decode(data_dir / "audio" / n), texts[n]) for n in names]
