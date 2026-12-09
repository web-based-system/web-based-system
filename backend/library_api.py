"""저장소(Library) API — 분할+삭제 요청 묶음, 모델, 실험, Unlearning 실행에 닉네임을 붙여 모아 둡니다.

app.py 의 기존 코드는 고치지 않고, 맨 아래에서
    import library_api
    library_api.register(sys.modules[__name__])
로 api·db·테이블을 넘겨받아 아래 API 와 /library 화면을 붙입니다 (step4_api.py 와 같은 방식).

항목은 따로 "등록" 하지 않아도 됩니다. 목록을 부를 때 DB 의 분할·삭제 요청·모델·실험·Unlearning 실행을
훑어서 아직 저장소에 없는 것을 자동으로 넣습니다. 닉네임은 실제 ID 와 상관없이 나중에 바꿀 수 있습니다.

  GET   /api/library/            저장소 목록 (?kind=pair|model|experiment|unlearning)
  GET   /api/library/{item_id}   항목 하나
  PATCH /api/library/{item_id}   닉네임 바꾸기 (빈 문자열이면 자동 이름으로 되돌림)
  PUT   /api/library/split-nickname/{split_id}
                                 분할을 만들 때 붙이는 닉네임. 이 분할의 삭제 요청에도 같은 닉네임이 자동으로 붙음
  GET   /library                 저장소 관리 화면

kind
  pair        분할 ID + 삭제 요청 ID 한 쌍 (항상 같이 쓰므로 닉네임 하나). 삭제 요청이 아직 없는 분할은 deletion_request_id 가 null
  model       학습한 모델 (model_id)
  experiment  실험 (experiment_id)
  unlearning  실험 결과에 M1~M4 를 다시 실행한 것 (run_id)
  method      Unlearning 개선에서 만든 M4 방법 (unlearning_method_id, m4_api.py)
"""
from flask import render_template, request
from flask_restx import Resource, fields
from sqlalchemy.exc import IntegrityError

import library_summary

KINDS = ("pair", "model", "experiment", "unlearning", "method")


def register(A):
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION

    class LibraryItemTable(db.Model):
        __tablename__ = "library_item"
        item_id = db.Column(db.String(100), primary_key=True)  # <kind>:<ref_id>
        kind = db.Column(db.String(12), nullable=False)
        ref_id = db.Column(db.String(60), nullable=False)  # pair 는 deletion_request_id (없으면 split_id)
        split_id = db.Column(db.String(40))
        deletion_request_id = db.Column(db.String(40))
        nickname = db.Column(db.String(80))  # 사용자가 정한 이름. null 이면 auto_name 을 보여 줌
        auto_name = db.Column(db.String(120), nullable=False)
        detail = db.Column(db.String(200))
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    class SplitNicknameTable(db.Model):
        """분할에 붙인 닉네임. 이 분할로 만든 삭제 요청(저장소의 pair)이 같은 닉네임을 물려받습니다."""
        __tablename__ = "library_split_nickname"
        split_id = db.Column(db.String(40), primary_key=True)
        nickname = db.Column(db.String(80), nullable=False)

    Item = LibraryItemTable
    SplitNick = SplitNicknameTable
    with A.app.app_context():
        db.create_all()  # 새 테이블만 만듭니다

    def stamp(dt):
        return dt.strftime("%m-%d %H:%M") if dt else ""

    def sync():
        """DB 에 있는데 저장소에 없는 것을 자동 등록합니다."""
        have = {i for (i,) in db.session.query(Item.item_id).all()}
        new = []
        split_nick = {n.split_id: n.nickname for n in SplitNick.query.all()}

        def add(kind, ref, name, split_id=None, del_id=None, detail=None, created=None, nickname=None):
            iid = f"{kind}:{ref}"
            if iid in have:
                return
            have.add(iid)
            new.append(Item(item_id=iid, kind=kind, ref_id=ref, split_id=split_id,
                            deletion_request_id=del_id, auto_name=name, detail=detail,
                            nickname=split_nick.get(split_id) if kind == "pair" else nickname,
                            created_at=created or A.utc_now()))

        splits = {s.split_id: s for s in A.Split.query.all()}
        with_del = set()
        for d in A.DeletionRequest.query.all():
            with_del.add(d.split_id)
            sp = splits.get(d.split_id)
            ds = sp.dataset_id if sp else "?"
            add("pair", d.deletion_request_id, f"{ds} · {d.scenario} · 시드{d.seed}",
                d.split_id, d.deletion_request_id,
                f"분할 {d.split_id} + 삭제 {d.deletion_request_id}")
        for sid, sp in splits.items():
            if sid not in with_del:
                add("pair", sid, f"{sp.dataset_id} · 분할만 · 시드{sp.seed}", sid, None,
                    f"분할 {sid} (삭제 요청 없음)", sp.created_at)
        for m in A.TrainedModel.query.all():
            tag = "Base" if m.deletion_request_id else "전체"
            add("model", m.model_id, f"{tag} 모델 · {stamp(m.created_at)}", m.split_id,
                m.deletion_request_id, f"모델 {m.model_id}", m.created_at)
        for e in A.Experiment.query.all():
            add("experiment", e.experiment_id, f"실험({e.run_mode}) · {stamp(e.created_at)}",
                e.split_id, e.deletion_request_id, f"실험 {e.experiment_id}", e.created_at)
        for r in A.ExperimentRun.query.all():
            add("unlearning", r.run_id, f"{r.method} 재실행({r.history}) · {stamp(r.created_at)}",
                None, None, f"{r.run_id} ← {r.experiment_id}", r.created_at)
        for um in (A.m4_api.UnlearningMethod.query.all() if getattr(A, "m4_api", None) else []):
            add("method", um.method_id, f"Unlearning 방법({um.preset}) · {stamp(um.created_at)}",
                detail=f"{um.method_id} ({um.preset})", created=um.created_at, nickname=um.name)
        if new:
            try:
                with db.session.begin_nested():
                    db.session.add_all(new)
            except IntegrityError:  # 두 요청이 동시에 같은 항목을 넣으면 먼저 넣은 쪽을 그대로 씁니다
                pass

    def view(i, S=None):
        """S: library_summary.Summarizer. 요약(summary)과 자동 이름은 부를 때마다 DB 에서 새로 계산합니다."""
        S = S or library_summary.Summarizer(A)
        sm = S.summarize(i)
        if i.auto_name != sm["name"]:  # 저장된 자동 이름도 새 규칙으로 맞춤 (닉네임은 건드리지 않음)
            i.auto_name = sm["name"]
        run = S.runs.get(i.ref_id) if i.kind == "unlearning" else None
        return {
            "summary": sm,
            "item_id": i.item_id, "kind": i.kind, "ref_id": i.ref_id,
            "split_id": i.split_id, "deletion_request_id": i.deletion_request_id,
            "experiment_id": run.experiment_id if run else None,
            "nickname": i.nickname, "display_name": i.nickname or i.auto_name,
            "detail": i.detail, "created_at": i.created_at,
        }

    ns = api.namespace("library", description="저장소: 분할+삭제 묶음 · 모델 · 실험 · Unlearning 실행의 닉네임 목록")

    item_model = api.model("LibraryItem", {
        "item_id": fields.String(example="model:model_3f2a..."),
        "kind": fields.String(description="pair / model / experiment / unlearning / method", example="model"),
        "ref_id": fields.String(description="실제 ID (pair 는 삭제 요청 ID, 삭제 요청이 없으면 분할 ID)"),
        "split_id": fields.String(description="pair 이면 분할 ID (모델·실험에도 채워짐)"),
        "deletion_request_id": fields.String(description="pair 이면 삭제 요청 ID. 없으면 null"),
        "experiment_id": fields.String(description="Unlearning 재실행의 원본 실험 ID. 없으면 null"),
        "nickname": fields.String(description="사용자가 정한 닉네임. 없으면 null"),
        "display_name": fields.String(description="화면에 보일 이름 (닉네임이 없으면 자동 이름)"),
        "detail": fields.String(description="실제 ID 안내"),
        "summary": fields.Raw(description="항목을 알아보기 위한 요약: {name, short, tags[], fields[{label,value}], links[{label,item_id}]}. "
                                          "빠진 정보는 '—'"),
        "created_at": fields.DateTime(),
    })
    item_list = api.model("LibraryList", {
        "schema_version": fields.String(example=V),
        "items": fields.List(fields.Nested(item_model)),
        "total": fields.Integer(),
    })
    nick_body = api.model("LibraryNickname", {
        "nickname": fields.String(required=True, description="새 닉네임 (최대 80자). 빈 문자열이면 자동 이름으로 되돌림", example="첫 CIFAR 실험"),
    })

    def get_or_abort(item_id):
        A.lock_job_records()
        sync()
        i = db.session.get(Item, item_id)
        if i is None:
            ns.abort(404, f"저장소에 {item_id} 가 없습니다")
        return i

    @ns.route("/")
    @ns.param("kind", "pair / model / experiment / unlearning / method", _in="query")
    class LibraryList(Resource):
        @ns.doc("저장소 목록")
        @ns.response(400, "kind 값이 잘못됨")
        @ns.marshal_with(item_list)
        def get(self):
            """저장소 목록 (최근 것부터). 호출할 때 새로 생긴 항목은 자동으로 들어옵니다"""
            kind = request.args.get("kind")
            if kind and kind not in KINDS:
                ns.abort(400, f"kind 는 {', '.join(KINDS)} 중 하나여야 합니다")
            A.lock_job_records()
            sync()
            q = Item.query
            if kind:
                q = q.filter_by(kind=kind)
            rows = q.order_by(Item.created_at.desc()).all()
            # 삭제 요청이 생긴 분할의 "분할만" 항목은 숨깁니다 (삭제 요청 항목이 대신합니다)
            has_del = {i.split_id for i in rows if i.kind == "pair" and i.deletion_request_id}
            if kind in (None, "pair"):
                has_del |= {d.split_id for d in A.DeletionRequest.query.all()}
            S = library_summary.Summarizer(A)
            items = [view(i, S) for i in rows
                     if not (i.kind == "pair" and not i.deletion_request_id and i.split_id in has_del)]
            db.session.commit()  # 바뀐 자동 이름 저장
            return {"schema_version": V, "items": items, "total": len(items)}

    @ns.route("/<string:item_id>")
    @ns.param("item_id", "예: model:model_3f2a...")
    class LibraryOne(Resource):
        @ns.doc("저장소 항목 하나")
        @ns.response(404, "없는 항목")
        @ns.marshal_with(item_model)
        def get(self, item_id):
            """항목 하나"""
            out = view(get_or_abort(item_id))
            db.session.commit()
            return out

        @ns.doc("닉네임 바꾸기")
        @ns.expect(nick_body)
        @ns.response(400, "닉네임이 문자열이 아니거나 80자 초과")
        @ns.response(404, "없는 항목")
        @ns.marshal_with(item_model)
        def patch(self, item_id):
            """닉네임을 바꿉니다. 실제 ID 는 그대로입니다"""
            i = get_or_abort(item_id)
            nick = (request.get_json(silent=True) or {}).get("nickname")
            if not isinstance(nick, str):
                ns.abort(400, "nickname 은 문자열이어야 합니다")
            nick = nick.strip()
            if len(nick) > 80:
                ns.abort(400, "닉네임은 80자까지입니다")
            i.nickname = nick or None
            if i.kind == "pair" and i.split_id:
                set_split_nick(i.split_id, nick)  # 이 분할로 앞으로 만들 삭제 요청도 같은 닉네임을 물려받음
            out = view(i)
            db.session.commit()
            return out

    def set_split_nick(split_id, nick):
        row = db.session.get(SplitNick, split_id)
        if nick and row:
            row.nickname = nick
        elif nick:
            db.session.add(SplitNick(split_id=split_id, nickname=nick))
        elif row:
            db.session.delete(row)

    @ns.route("/split-nickname/<string:split_id>")
    @ns.param("split_id", "분할 ID")
    class SplitNickname(Resource):
        @ns.doc("분할 닉네임 붙이기")
        @ns.expect(nick_body)
        @ns.response(400, "닉네임이 문자열이 아니거나 80자 초과")
        @ns.response(404, "없는 분할")
        @ns.marshal_with(item_model)
        def put(self, split_id):
            """분할을 만들 때 닉네임을 붙입니다. 이 분할의 삭제 요청에도 같은 닉네임이 자동으로 붙습니다"""
            A.lock_job_records()
            if db.session.get(A.Split, split_id) is None:
                ns.abort(404, f"분할 {split_id} 가 없습니다")
            nick = (request.get_json(silent=True) or {}).get("nickname")
            if not isinstance(nick, str):
                ns.abort(400, "nickname 은 문자열이어야 합니다")
            nick = nick.strip()
            if len(nick) > 80:
                ns.abort(400, "닉네임은 80자까지입니다")
            set_split_nick(split_id, nick)
            sync()
            # 이미 저장소에 있는 이 분할의 항목(분할만 / 아직 닉네임 없는 삭제 요청)에도 반영
            for i in Item.query.filter_by(kind="pair", split_id=split_id).all():
                if nick and not i.nickname:
                    i.nickname = nick
            item = (Item.query.filter_by(kind="pair", split_id=split_id)
                    .order_by(Item.created_at.desc()).first())
            out = view(item)
            db.session.commit()
            return out

    def library_page():
        """저장소 관리 화면 (닉네임 편집)"""
        return render_template("library.html")

    A.app.add_url_rule("/library", "library_page", library_page)
    return Item, SplitNick
