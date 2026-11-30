# NSMC 한국어 영화 리뷰 감성 분석

한국어 영화 리뷰 한 문장을 입력받아 부정(0) 또는 긍정(1)으로 분류한다. 문자 단위 TextCNN을 직접 구성하고, 다수 클래스 기준선과 비교한다. TextCNN 두 실험의 변경 요인은 드롭아웃 비율이다.

## 결과

| 실험 | 설정 | 최적 epoch | Valid Accuracy | Valid macro-F1 | Test Accuracy | Test macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| A | 학습셋 다수 클래스인 부정으로 고정 | — | 50.11% | 0.3338 | 49.74% | 0.3322 |
| **B** | **TextCNN, dropout 0.10** | **6** | **83.59%** | **0.8359** | **83.21%** | **0.8321** |
| C | TextCNN, dropout 0.50 | 6 | 82.53% | 0.8253 | 82.51% | 0.8251 |

각 TextCNN에서 검증 macro-F1이 최고인 epoch의 가중치를 저장했다. 두 후보 중 모델 B를 검증 macro-F1으로 선택한 뒤 고정된 체크포인트로 전체 테스트 분할을 평가했다. B는 A보다 테스트 정확도가 33.47%p 높았고, C보다 테스트 macro-F1이 0.0070 높았다. 이 차이는 seed 42에서 관찰한 값이다.

혼동행렬의 행은 정답, 열은 예측이며 순서는 부정·긍정이다. B의 테스트 혼동행렬은 `[[20445, 3725], [4433, 19989]]`이다. Accuracy는 전체 중 맞힌 비율이다. Macro-F1은 부정과 긍정 각각의 F1을 구해 동일한 비중으로 평균한다. [모델별 혼동행렬·클래스 지표](results/test_metrics.json) · [오답 10건·길이별 성능·새 입력 5건](results/analysis.md)

## 설치와 실행

검증 환경은 Linux x86-64, Python 3.12.14, PyTorch 2.9.1+cpu, NumPy 2.2.6, CPU 스레드 1개다. 원본 데이터와 패키지를 처음 받으려면 인터넷 연결이 필요하다. 아래 명령은 저장소 루트에서 실행한다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

macOS의 경우 PyPI에서 `python -m pip install -r requirements.txt`로 설치한다. Windows PowerShell의 가상환경 활성화 명령은 `.venv\Scripts\Activate.ps1`이다. 결과는 위 Linux 환경에서 검증했다.

```bash
python -m nsmc prepare
python -m nsmc train
python -m nsmc evaluate
python -m nsmc predict --file examples.json --out results/new_predictions.json
python -m nsmc predict --text "배우들 연기가 좋아서 이야기에 몰입했다."
```

- `prepare`는 공식 TSV 두 파일을 내려받고 해시를 확인한다. 분할을 `data/prepared/`에 쓰고 `vocab.json`, `results/data_summary.json`, `results/token_examples.json`을 생성한다.
- `train`은 train에서 학습하고 valid에서만 점수를 계산한다. `checkpoints/` 아래에 B·C 가중치를 저장하고, `results/selection.json`에 epoch별 검증 점수와 선택 모델을 기록한다.
- `evaluate`는 저장한 A·B·C 설정으로 동일한 test를 평가해 `results/test_metrics.json`을 생성한다. 선택 모델의 전체 오답 목록은 로컬 `checkpoints/test_errors.json`에 저장한다.
- `predict`는 기본으로 검증에서 선택된 모델을 불러온다. `--model A`, `--model B`, `--model C`로 모델을 지정할 수 있다. 새 입력 시연은 테스트 점수에 합산하지 않는다.

원본 및 정제 데이터, 가중치, 가상환경, 캐시는 `.gitignore`에 포함했다. 새로 복제한 저장소에서는 위 명령으로 가중치를 재학습한다. 학습 순서와 모델 초기화 및 드롭아웃에 seed 42를 사용한다. CPU 스레드 1개와 PyTorch의 결정적 연산 설정으로 실험을 두 번 실행해 결과를 확인했다.

## 데이터와 분할

[NSMC 공식 저장소](https://github.com/e9t/nsmc/tree/cc0670e872d4ac27bfe36c87456783004b39ef6c)의 `ratings_train.txt` 150,000건과 `ratings_test.txt` 50,000건을 사용했다. 평점 1–4점은 부정, 9–10점은 긍정이며 중립 평점은 데이터에 없다. 소스 커밋과 파일별 SHA-256은 [데이터 요약](results/data_summary.json)에 기록했다.

1. Unicode NFKC, 영문 casefold, 연속·양끝 공백 정리를 적용한 뒤 빈 리뷰를 원본 train에서 5건, 원본 test에서 3건 제외했다.
2. 같은 텍스트의 구두점·띄어쓰기 변형을 묶기 위해 별도의 중복 키에서 공백과 Unicode 구두점을 제거했다. 구두점만으로 된 리뷰는 공백만 제거한 문자열을 키로 사용했다. 소스별로 라벨이 충돌하는 그룹 전체를 제외하고, 나머지는 원본 순서상 첫 리뷰만 남겼다.
3. 공식 test를 우선 유지하고, 원본 test의 유효 텍스트와 키가 겹친 train 후보 1,030건을 제거했다. 이 단계는 test 라벨 없이 키만 비교한다. 정리한 공식 train에서 라벨별 약 10%를 seed 42로 뽑아 valid로 사용했다.

| 분할 | 부정 | 긍정 | 합계 |
|---|---:|---:|---:|
| Train | 64,468 | 64,182 | 128,650 |
| Valid | 7,163 | 7,131 | 14,294 |
| Test | 24,170 | 24,422 | 48,592 |

정제 후 같은 중복 키가 두 분할 사이에 없는 것을 검사했다. 이 키는 구두점·공백 변형을 묶지만 오타·의역을 모두 검출할 수는 없다. 보고된 점수는 정리한 공식 test 하위집합을 사용한다.

## 어휘와 모델

문자 토큰은 정규화한 문장의 Unicode 코드포인트 하나다. 공백과 구두점도 입력에 남긴다. train에서만 토큰 빈도를 세고 5회 이상인 문자에 빈도 내림차순으로 ID를 부여했다. 빈도가 같으면 코드포인트 오름차순이다. 어휘는 특수 토큰 2개를 포함해 1,803개다. `<PAD>`는 0, `<UNK>`는 1이다. 검증 토큰 522,792개 중 204개가 미등록으로, 절단·패딩 전 UNK 비율은 **0.0390%**다.

| 문장 | 토큰 (␠는 공백) | ID |
|---|---|---|
| 연기가 정말 좋았다! | 연 기 가 ␠ 정 말 ␠ 좋 았 다 ! | `59 17 11 2 44 52 2 70 120 5 32` |
| CG는 좋았지만 결말은 실망이다. | c g 는 ␠ 좋 았 지 만 ␠ 결 말 은 ␠ 실 망 이 다 . | `348 368 6 2 70 120 8 22 2 224 52 24 2 136 209 4 5 3` |
| 연출은 좋았다 🎞️ | 연 출 은 ␠ 좋 았 다 ␠ 🎞 U+FE0F | `59 222 24 2 70 120 5 2 1 1` |

[전체 어휘](vocab.json) · [토큰 → ID 출력](results/token_examples.json)

TextCNN은 앞에서 96개 토큰을 사용하고, 길이가 짧으면 오른쪽을 패딩한다. 24차원 임베딩, 폭 5의 1D 합성곱(채널 32), ReLU, 패딩 위치를 제외한 최대·평균 풀링, 드롭아웃, 선형 분류층을 거친다. B와 C는 분할·어휘·초기화·배치 순서·최대 epoch·평가 대상을 공유한다. 학습 설정은 AdamW(학습률 0.002, weight decay 0.01), 교차 엔트로피, batch 256, 최대 6 epoch다. 검증 점수가 같을 때는 먼저 도달한 epoch를 저장하고, B와 C의 검증 점수가 같을 때는 B를 선택한다. [설정 파일](config.json) · [구현 및 AI 사용 내역](changes.md)
