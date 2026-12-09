"""저장소 항목 요약 — 항목을 알아보기 쉽게 하는 태그·설정·연결 항목을 DB 에서 모아 만듭니다.

library_api.py 가 불러 씁니다. 값은 저장하지 않고 부를 때마다 계산하므로 예전에 만든 항목도 그대로 동작하고,
빠진 정보는 "—" 로 보입니다. 항목 하나의 요약 모양은 아래와 같습니다.

    {
      "name":   "cifar10 · S2 · 3 cat · 시드21",    # 닉네임이 없을 때 보일 자동 이름
      "short":  "S2 한 클래스 · 3 cat · 500장",      # 선택 목록 옆에 붙는 한 줄
      "tags":   ["CIFAR-10", "S2 한 클래스", ...],   # 행 옆의 작은 칩
      "fields": [{"label": "시드", "value": "21"}],  # 펼치면 보이는 전체 설정
      "links":  [{"label": "분할+삭제", "item_id": "pair:..."}]  # 연결 항목
    }
"""
import json

DATASET_NAMES = {"cifar10": "CIFAR-10", "svhn": "SVHN"}
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SCENARIO_NAMES = {"S1": "고르게 삭제", "S2": "한 클래스 집중"}
SCENARIO_SHORT = {"S1": "고르게", "S2": "클래스집중"}
TAG_NAMES = {"B0": "공개 기준", "B1": "기본 모델", "B2": "개선 모델", "B3": "재학습 튜닝"}
METHOD_NAMES = {"M0": "삭제 전", "M1": "메모리 삭제", "M2": "재학습", "M3": "복원·재학습", "M4": "맞춤 삭제"}
RUN_MODE_NAMES = {"mock": "미리보기", "research": "정식"}
DASH = "—"


def tag_label(t):
    return TAG_NAMES.get(t, t or DASH)


def method_label(m):
    return METHOD_NAMES.get(m, m or DASH)


def mode_label(mode):
    return RUN_MODE_NAMES.get(mode, mode or DASH)


def ds_name(ds_id):
    return DATASET_NAMES.get(ds_id, ds_id or DASH)


def class_name(ds_id, c):
    if c is None:
        return DASH
    if ds_id == "cifar10" and 0 <= c < 10:
        return f"{c} {CIFAR_CLASSES[c]}"
    return f"숫자 {c}" if ds_id == "svhn" else f"{c}"


def pct(x):
    return f"{x * 100:.1f}%" if isinstance(x, (int, float)) else DASH


def num(x):
    return f"{x:g}" if isinstance(x, (int, float)) else DASH


def stamp(dt):
    return dt.strftime("%m-%d %H:%M") if dt else DASH


def clip(s, n=120):
    return s if len(s) <= n else s[: n - 1] + "…"


def _ts(x):
    return x.created_at.timestamp() if x.created_at else 0


def field(label, value):
    return {"label": label, "value": DASH if value in (None, "") else str(value)}


class Summarizer:
    """DB 를 한 번만 훑어 두고 항목마다 요약을 돌려줍니다."""

    def __init__(self, A):
        self.A = A
        self.splits = {s.split_id: s for s in A.Split.query.all()}
        self.dels = {d.deletion_request_id: d for d in A.DeletionRequest.query.all()}
        self.models = {m.model_id: m for m in A.TrainedModel.query.all()}
        self.exps = {e.experiment_id: e for e in A.Experiment.query.all()}
        self.runs = {r.run_id: r for r in A.ExperimentRun.query.all()}
        self.jobs = {j.job_id: j for j in A.Job.query.all()}
        m4 = getattr(A, "m4_api", None)
        self.methods = {u.method_id: u for u in (m4.UnlearningMethod.query.all() if m4 else [])}
        # 연결 개수
        self.models_of_split, self.exps_of_split = {}, {}
        self.exps_of_model, self.exps_of_method, self.runs_of_exp = {}, {}, {}
        for m in self.models.values():
            self.models_of_split.setdefault((m.split_id, m.deletion_request_id), []).append(m)
        for e in self.exps.values():
            self.exps_of_split.setdefault((e.split_id, e.deletion_request_id), []).append(e)
            cfg = e.config or {}
            if cfg.get("model_id"):
                self.exps_of_model.setdefault(cfg["model_id"], []).append(e)
            if cfg.get("unlearning_method_id"):
                self.exps_of_method.setdefault(cfg["unlearning_method_id"], []).append(e)
        for r in self.runs.values():
            self.runs_of_exp.setdefault(r.experiment_id, []).append(r)
        self._metrics = {}

    # ---------------------------------------------------------- 공통
    def status(self, job_id):
        j = self.jobs.get(job_id)
        return j.status if j else None

    def pair_label(self, split_id, del_id):
        """'CIFAR-10 · 클래스집중 · 3 cat · 시드21' 꼴의 사람이 읽는 묶음 이름"""
        sp, d = self.splits.get(split_id), self.dels.get(del_id)
        ds = ds_name(sp.dataset_id) if sp else "?"
        if d is None:
            return f"{ds} · 분할만 · 시드{sp.seed if sp else '?'}"
        parts = [ds, SCENARIO_SHORT.get(d.scenario, d.scenario)]
        if d.scenario == "S2":
            parts.append(class_name(sp.dataset_id if sp else None, d.target_class))
        parts.append(f"시드{d.seed}")
        return " · ".join(parts)

    def scenario_text(self, del_id):
        d = self.dels.get(del_id)
        if d is None:
            return DASH
        s = SCENARIO_NAMES.get(d.scenario, d.scenario)
        return s + (f" ({class_name(self.splits[d.split_id].dataset_id if d.split_id in self.splits else None, d.target_class)})"
                    if d.scenario == "S2" else "")

    def link_pair(self, split_id, del_id):
        if del_id and del_id in self.dels:
            return {"label": "분할+삭제 " + self.pair_label(split_id, del_id), "item_id": f"pair:{del_id}"}
        if split_id in self.splits:
            return {"label": "분할 " + self.pair_label(split_id, None), "item_id": f"pair:{split_id}"}
        return None

    def model_tag(self, m):
        cfg = m.config or {}
        j = self.jobs.get(m.job_id)
        tag = ((j.result or {}).get("model_tag") if j else None) or cfg.get("model_tag")
        if tag:
            return tag
        if not m.deletion_request_id:
            return "전체"
        try:
            return "B1" if self.A.improve.is_default(cfg) else "B2"
        except Exception:
            return "B1"

    def read_metrics(self, exp_id):
        if exp_id not in self._metrics:
            rows = None
            try:
                p = self.A.experiment_dir(exp_id) / "metrics.json"
                if p.is_file():
                    rows = json.loads(p.read_text())["rows"]
            except Exception:
                rows = None
            self._metrics[exp_id] = rows
        return self._metrics[exp_id]

    # ---------------------------------------------------------- 종류별
    def summarize(self, i):
        fn = getattr(self, "_" + i.kind, None)
        out = fn(i) if fn else None
        if out is None:
            out = {"name": i.auto_name, "short": "", "tags": [], "fields": [], "links": []}
        out["links"] = [l for l in out["links"] if l]
        out["name"] = clip(out["name"])
        return out

    def _pair(self, i):
        sp, d = self.splits.get(i.split_id), self.dels.get(i.deletion_request_id)
        ds = sp.dataset_id if sp else None
        key = (i.split_id, i.deletion_request_id)
        models = self.models_of_split.get(key, [])
        exps = self.exps_of_split.get(key, [])
        links = [{"label": f"{tag_label(self.model_tag(m))} · {stamp(m.created_at)}", "item_id": f"model:{m.model_id}"}
                 for m in sorted(models, key=_ts, reverse=True)[:8]]
        links += [{"label": f"실험({mode_label(e.run_mode)}) · {stamp(e.created_at)}", "item_id": f"experiment:{e.experiment_id}"}
                  for e in sorted(exps, key=_ts, reverse=True)[:8]]
        if d is None:
            return {
                "name": self.pair_label(i.split_id, None),
                "short": f"{ds_name(ds)} · 삭제 요청 없음",
                "tags": [ds_name(ds), "분할만", f"시드{sp.seed}" if sp else "시드—"],
                "fields": [field("데이터셋", ds_name(ds)), field("분할 ID", i.split_id), field("삭제 요청", "아직 없음"),
                           field("시드", sp.seed if sp else None), field("만든 시각", stamp(sp.created_at if sp else None))],
                "links": links,
            }
        cls = class_name(ds, d.target_class) if d.scenario == "S2" else None
        scen = SCENARIO_NAMES.get(d.scenario, d.scenario)
        tags = [ds_name(ds), scen] + ([cls] if cls else []) + [f"시드{d.seed}", f"삭제 {d.episode_count}장"]
        return {
            "name": self.pair_label(i.split_id, i.deletion_request_id),
            "short": " · ".join([ds_name(ds), SCENARIO_SHORT.get(d.scenario, d.scenario)] + ([cls] if cls else []) + [f"시드{d.seed}", f"{d.episode_count}장"]),
            "tags": tags + [f"모델 {len(models)}", f"실험 {len(exps)}"],
            "fields": [
                field("데이터셋", ds_name(ds)), field("시나리오", scen), field("지울 클래스", cls),
                field("시드", d.seed), field("삭제할 이미지 수", f"{d.episode_count}장"),
                field("Base(남길) 이미지 수", f"{d.base_count}장"),
                field("만든 모델 수", len(models)), field("만든 실험 수", len(exps)),
                field("분할 ID", i.split_id), field("삭제 요청 ID", i.deletion_request_id),
                field("만든 시각", stamp(d.created_at)),
            ],
            "links": links,
        }

    def _model(self, i):
        m = self.models.get(i.ref_id)
        if m is None:
            return None
        cfg = m.config or {}
        j = self.jobs.get(m.job_id)
        res = (j.result or {}) if j else {}
        final = res.get("final") or {}
        sp = self.splits.get(m.split_id)
        ds = sp.dataset_id if sp else None
        tag = tag_label(self.model_tag(m))
        status = j.status if j else None
        val = (final.get("validation") or {}).get("accuracy")
        test = (final.get("public_test") or {}).get("accuracy")
        secs = res.get("training_seconds")
        epochs = cfg.get("epochs")
        arch = cfg.get("architecture", "spec")
        exps = self.exps_of_model.get(m.model_id, [])
        if test is not None:
            name = f"{tag} · {ds_name(ds)} · Test {pct(test)}"
        elif status in ("queued", "running"):
            name = f"{tag} · {ds_name(ds)} · 학습 중"
        elif status == "failed":
            name = f"{tag} · {ds_name(ds)} · 학습 실패"
        else:
            name = f"{tag} · {ds_name(ds)} · {stamp(m.created_at)}"
        short = " · ".join(x for x in [tag, ds_name(ds), f"Test {pct(test)}" if test is not None else (
            "학습 중" if status in ("queued", "running") else None), f"{epochs}에폭" if epochs else None] if x)
        es = cfg.get("early_stopping") or {}
        return {
            "name": name, "short": short,
            "tags": [tag, ds_name(ds), arch, f"{epochs}에폭" if epochs else DASH, f"lr {num(cfg.get('lr'))}",
                     f"Val {pct(val)}", f"Test {pct(test)}", f"실험 {len(exps)}"],
            "fields": [
                field("모델 태그", tag), field("데이터셋", ds_name(ds)),
                field("학습에 쓴 데이터", "Base (삭제 대상 제외)" if m.deletion_request_id else "Train 전체"),
                field("구조", arch), field("에폭", epochs), field("Batch 크기", cfg.get("batch_size")),
                field("학습률(lr)", num(cfg.get("lr"))), field("Optimizer", cfg.get("optimizer", "adam")),
                field("weight decay", num(cfg.get("weight_decay"))), field("dropout", num(cfg.get("dropout"))),
                field("Augmentation", cfg.get("augmentation", "none")),
                field("조기 종료", "사용" if es.get("enabled") else "사용 안 함"),
                field("시드", cfg.get("seed")),
                field("Validation 정확도", pct(val)), field("Public Test 정확도", pct(test)),
                field("학습 시간", f"{secs:g}초" if isinstance(secs, (int, float)) else None),
                field("상태", status), field("Base 로 쓴 실험 수", len(exps)),
                field("만든 시각", stamp(m.created_at)),
            ],
            "links": [self.link_pair(m.split_id, m.deletion_request_id)] + [
                {"label": f"실험({mode_label(e.run_mode)}) · {stamp(e.created_at)}", "item_id": f"experiment:{e.experiment_id}"}
                for e in sorted(exps, key=_ts, reverse=True)[:8]],
        }

    def _headline(self, exp_id):
        rows = self.read_metrics(exp_id)
        if not rows:
            return None, []
        methods = sorted({r.get("method") for r in rows if r.get("method")})
        parts = []
        for r in rows:
            if r.get("method") == "M2" and isinstance((r.get("gap") or {}).get("forget"), (int, float)):
                parts.append(f"{r['history']} {r['gap']['forget']:.3f}")
        head = ("재학습 Forget Gap " + " / ".join(parts)) if parts else None
        return head, methods

    def _experiment(self, i):
        e = self.exps.get(i.ref_id)
        if e is None:
            return None
        cfg = e.config or {}
        sp, d = self.splits.get(e.split_id), self.dels.get(e.deletion_request_id)
        ds = sp.dataset_id if sp else None
        m = self.models.get(cfg.get("model_id"))
        raw_tag = self.model_tag(m) if m else DASH
        tag = tag_label(raw_tag) if raw_tag != DASH else DASH
        status = self.status(e.job_id)
        head, methods = self._headline(e.experiment_id)
        um = cfg.get("unlearning_method_id")
        scen = SCENARIO_SHORT.get(d.scenario, d.scenario) if d else DASH
        cls = class_name(ds, d.target_class) if d and d.scenario == "S2" else None
        rmode = mode_label(e.run_mode)
        name = " · ".join([ds_name(ds) if ds else "?", scen] + ([cls] if cls else []) + ([tag] if tag != DASH else []) + [rmode])
        short = " · ".join(x for x in [ds_name(ds), scen, cls, tag if tag != DASH else None, rmode,
                                      head or (status if status != "succeeded" else None)] if x)
        runs = self.runs_of_exp.get(e.experiment_id, [])
        links = [self.link_pair(e.split_id, e.deletion_request_id)]
        if m:
            links.append({"label": f"{tag} · {stamp(m.created_at)}", "item_id": f"model:{m.model_id}"})
        if um in self.methods:
            links.append({"label": f"맞춤 삭제 방법 {self.methods[um].preset}", "item_id": f"method:{um}"})
        links += [{"label": f"{method_label(r.method)} 재실행({r.history})", "item_id": f"unlearning:{r.run_id}"} for r in runs[:6]]
        method_labels = [method_label(x) for x in methods]
        return {
            "name": name, "short": short,
            "tags": [ds_name(ds), scen] + ([cls] if cls else []) + ([tag] if tag != DASH else []) + [rmode]
                    + ([", ".join(method_labels)] if method_labels else []) + ([f"방법 {um[:10]}…"] if um else [])
                    + ([head] if head else ([status] if status else [])),
            "fields": [
                field("데이터셋", ds_name(ds)), field("시나리오", self.scenario_text(e.deletion_request_id)),
                field("모델 구분", tag), field("실행 방식", rmode), field("상태", status),
                field("실행한 방법", ", ".join(method_labels) if method_labels else None),
                field("맞춤 삭제 방법 ID", um), field("대표 지표", head),
                field("시드", cfg.get("seed")), field("Batch 크기", cfg.get("batch_size")),
                field("추가 학습률", num(cfg.get("lr"))), field("Fine-tuning", f"{cfg.get('ft_steps')} Update · lr {num(cfg.get('ft_lr'))}"
                                                                if cfg.get("ft_steps") else None),
                field("다시 실행 수", len(runs)), field("만든 시각", stamp(e.created_at)),
            ],
            "links": links,
        }

    def _unlearning(self, i):
        r = self.runs.get(i.ref_id)
        if r is None:
            return None
        e = self.exps.get(r.experiment_id)
        label = self.pair_label(e.split_id, e.deletion_request_id) if e else DASH
        status = self.status(r.job_id)
        cfg = r.config or {}
        mlab = method_label(r.method)
        return {
            "name": f"{mlab} 재실행({r.history}) · {label}",
            "short": f"{mlab} · {r.history} · {label}",
            "tags": [mlab, r.history, label] + ([status] if status else []),
            "fields": [field("방법", mlab), field("대상 모델", f"{r.history} (Early/Late)"), field("원래 실험", r.experiment_id),
                       field("상태", status), field("설정", json.dumps(cfg, ensure_ascii=False)[:120] if cfg else None),
                       field("만든 시각", stamp(r.created_at))],
            "links": [{"label": "원래 실험 · " + label, "item_id": f"experiment:{r.experiment_id}"}],
        }

    def _method(self, i):
        u = self.methods.get(i.ref_id)
        if u is None:
            return None
        p = u.params or {}
        o, r = p.get("older") or {}, p.get("recent") or {}
        exps = self.exps_of_method.get(u.method_id, [])

        def side(s):
            return f"lr {num(s.get('lr'))} · {s.get('steps', DASH)} Update" + (" · 복원" if s.get("restore_best") else "")
        return {
            "name": f"맞춤 삭제 방법({u.preset}) · {stamp(u.created_at)}",
            "short": f"{u.preset} · 앞쪽 lr {num(o.get('lr'))} · 뒤쪽 lr {num(r.get('lr'))}",
            "tags": [u.preset or DASH, f"앞쪽 lr {num(o.get('lr'))}", f"뒤쪽 lr {num(r.get('lr'))}",
                     f"Update {o.get('steps', DASH)}/{r.get('steps', DASH)}", "복원 사용" if (o.get("restore_best") or r.get("restore_best")) else "복원 없음",
                     f"실험 {len(exps)}"],
            "fields": [field("프리셋", u.preset), field("앞쪽 노출 설정", side(o)), field("뒤쪽 노출 설정", side(r)),
                       field("앞쪽 복원", "예" if o.get("restore_best") else "아니오"),
                       field("뒤쪽 복원", "예" if r.get("restore_best") else "아니오"),
                       field("쓴 실험 수", len(exps)), field("만든 시각", stamp(u.created_at))],
            "links": [{"label": f"실험({mode_label(e.run_mode)}) · {stamp(e.created_at)}", "item_id": f"experiment:{e.experiment_id}"}
                      for e in sorted(exps, key=_ts, reverse=True)[:8]],
        }
