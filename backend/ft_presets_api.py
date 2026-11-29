"""Fine-tuning 설정(B3 방식) 저장 API — flask-restx Namespace / Resource.

app.py 의 기존 코드를 고치지 않으려고 따로 둔 파일입니다 (step4_api.py 와 같은 방식).
app.py 맨 아래에서
    import ft_presets_api
    ft_presets_api.register(sys.modules[__name__])
로 app.py 의 api·db 를 넘겨받아 아래 API 를 붙입니다.

/improve(모델 · 설정) 화면에서 Fine-tuning(M2) 설정에 이름을 붙여 저장하고,
/experiments(실험) 화면에서 그 설정을 골라 M2 를 다시 실행합니다 (= B3 결과).

  GET  /api/ft-presets/               저장한 Fine-tuning 설정 목록
  POST /api/ft-presets/               Fine-tuning 설정 저장
  GET  /api/ft-presets/{preset_id}    설정 하나
"""
from flask_restx import Resource, fields

import improve

FtPreset = None  # register() 에서 만드는 DB 테이블


def register(A):
    """A = app.py 모듈. 이 함수 안에서 Namespace·Resource 를 만들어 A.api 에 붙입니다."""
    global FtPreset
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION

    class FtPresetTable(db.Model):
        """이름을 붙여 저장한 Fine-tuning(M2) 설정. 실험 화면에서 골라 B3 를 만듭니다."""

        __tablename__ = "ft_preset"
        preset_id = db.Column(db.String(40), primary_key=True)  # ft_ + UUID
        name = db.Column(db.String(100), nullable=False)
        config = db.Column(db.JSON, nullable=False)  # {ft_steps, ft_lr, ft_layers, ft_retain, ft_early_stopping}
        notes = db.Column(db.Text)
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    FtPreset = FtPresetTable
    with A.app.app_context():
        db.create_all()  # 새 테이블만 만듭니다 (기존 테이블은 그대로)

    ns = api.namespace("ft-presets", description="Fine-tuning(M2) 설정 저장 — 실험 화면에서 B3 를 만들 때 씁니다")

    preset_input = api.model("FtPresetInput", {
        "name": fields.String(required=True, description="설정 이름", example="lr 0.0005 · 분류기만"),
        "config": fields.Raw(required=True, description="ft_steps, ft_lr, ft_layers, ft_retain, ft_early_stopping. "
                                                       "고를 수 있는 값은 GET /api/improvements/options 의 fine_tuning",
                             example={"ft_steps": 50, "ft_lr": 0.0005, "ft_layers": "classifier",
                                      "ft_retain": "random"}),
        "notes": fields.String(description="메모"),
    })
    preset_model = api.inherit("FtPreset", preset_input, {
        "schema_version": fields.String(example=V),
        "preset_id": fields.String(readonly=True, example="ft_3f2a..."),
        "improved": fields.Boolean(description="명세서 7장 기본 M2 와 다른가 (다르면 결과가 B3 로 표시됨)"),
        "created_at": fields.DateTime(),
    })

    def view(p):
        return {"schema_version": V, "preset_id": p.preset_id, "name": p.name, "config": p.config,
                "notes": p.notes, "improved": improve.is_improved_ft(p.config), "created_at": p.created_at}

    def clean(config):
        """M2 설정 키만 남기고 값을 확인합니다. 틀리면 400."""
        if not isinstance(config, dict):
            ns.abort(400, "config 는 객체여야 합니다")
        keys = ("ft_steps", "ft_lr", *improve.FT_DEFAULTS)
        out = {k: config[k] for k in keys if config.get(k) is not None}
        try:
            improve.check_unlearning_config(out)  # POST /api/unlearning 과 같은 확인
        except (TypeError, ValueError) as e:
            ns.abort(400, str(e))
        return out

    @ns.route("/")
    class FtPresetList(Resource):
        @ns.doc("Fine-tuning 설정 목록")
        @ns.marshal_list_with(preset_model)
        def get(self):
            """저장한 Fine-tuning 설정 목록 (최근 것부터)"""
            return [view(p) for p in FtPreset.query.order_by(FtPreset.created_at.desc())]

        @ns.doc("Fine-tuning 설정 저장")
        @ns.expect(preset_input, validate=True)
        @ns.response(400, "설정 값이 범위를 벗어났습니다")
        @ns.marshal_with(preset_model, code=201)
        def post(self):
            """Fine-tuning(M2) 설정에 이름을 붙여 저장한다 (학습은 하지 않음)"""
            p = api.payload
            preset = FtPreset(preset_id=A.new_id("ft"), name=p["name"].strip() or "이름 없음",
                              config=clean(p["config"]), notes=p.get("notes"))
            db.session.add(preset)
            db.session.commit()
            return view(preset), 201, {"Location": f"/api/ft-presets/{preset.preset_id}"}

    @ns.route("/<string:preset_id>")
    @ns.param("preset_id", "설정 ID (ft_...)")
    @ns.response(404, "그 ID 의 설정이 없습니다")
    class FtPresetItem(Resource):
        @ns.doc("Fine-tuning 설정 보기")
        @ns.marshal_with(preset_model)
        def get(self, preset_id):
            """설정 하나를 돌려준다"""
            p = db.session.get(FtPreset, preset_id)
            if p is None:
                ns.abort(404, f"{preset_id} 가 없습니다")
            return view(p)
