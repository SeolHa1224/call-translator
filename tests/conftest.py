import sys
from pathlib import Path

# 모듈이 프로젝트 루트에 평평하게 있어서 테스트에서 import 되게 경로 추가
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
