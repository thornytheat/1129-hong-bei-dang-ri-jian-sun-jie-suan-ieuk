from __future__ import annotations

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge, UnsupportedMediaType

from .pipeline import run
from .drawer_close.loss_close import LossCloseBook, LossCloseError, VersionSwitchError

MODULES = (('bake_lots', '炉次流水'), ('waste_reconcile', '损耗核算'), ('leftover_curve', '余货拟合'), ('markdown_bands', '折价区间'), ('shelf_action', '促销限量'), ('drawer_close', '日结汇总'))
application = Flask(__name__, static_folder="web/static", template_folder="web/templates")
application.config["MAX_CONTENT_LENGTH"] = 8192
application.json.sort_keys = False
application.json.sort_keys = False
_initial_snapshot = None
_initial_lock = Lock()
LOSS_CLOSE_BOOK = LossCloseBook()


def snapshot(capacity=None):
    business_result = run(capacity)
    if len(business_result["stages"]) != len(MODULES):
        raise RuntimeError("运行证据缺少业务环节")
    content = json.dumps(business_result, ensure_ascii=False, allow_nan=False, sort_keys=True)
    return {**business_result, "run_id": sha256(content.encode()).hexdigest()[:12]}


def initial_snapshot():
    global _initial_snapshot
    with _initial_lock:
        if _initial_snapshot is None:
            _initial_snapshot = snapshot()
    return _initial_snapshot


def parse_capacity(value):
    if type(value) is not int or not 1 <= value <= 100:
        raise ValueError("请输入 1 到 100 之间的整数")
    return value


@application.get("/")
def index():
    return render_template("index.html", modules=MODULES)


@application.get("/health")
def health():
    return jsonify(status="ok", service="bakerylot")


@application.get("/api/overview")
def overview():
    return jsonify(initial_snapshot())


@application.post("/api/scenario")
def scenario():
    try:
        body = request.get_json()
        if not isinstance(body, dict) or set(body) != {"capacity"}:
            raise ValueError("请提交仅包含 capacity 的 JSON 对象")
        capacity = parse_capacity(body["capacity"])
    except (BadRequest, UnsupportedMediaType, ValueError):
        return jsonify(code="INVALID_SCENARIO", message="请输入 1 到 100 之间的整数"), 400
    return jsonify(snapshot(capacity))


@application.get("/api/stages/<module>")
def stage_evidence(module):
    positions = {slug: index for index, (slug, _) in enumerate(MODULES)}
    if module not in positions or not re.fullmatch(r"[a-z_]+", module):
        return jsonify(code="UNKNOWN_STAGE", message="找不到该业务环节"), 404
    raw_capacity = request.args.get("capacity")
    try:
        result = initial_snapshot() if raw_capacity is None else snapshot(parse_capacity(int(raw_capacity)))
    except ValueError:
        return jsonify(code="INVALID_SCENARIO", message="请输入 1 到 100 之间的整数"), 400
    return jsonify(run_id=result["run_id"], **result["stages"][positions[module]])


def _closure_payload(body):
    if not isinstance(body, dict):
        raise ValueError("INVALID_LOSS_CLOSE_PAYLOAD")
    payload = dict(body)
    for source, target in (
        ("shift", "shift_id"), ("shift_key", "shift_id"), ("id", "shift_id"),
        ("slips", "receipts"), ("register_receipts", "receipts"),
        ("plans", "authorizations"), ("discount_authorizations", "authorizations"),
        ("voucher_campaigns", "campaigns"), ("coupons", "campaigns"),
        ("samples", "review_samples"), ("risk_samples", "review_samples"),
    ):
        if source in payload and target not in payload:
            payload[target] = payload[source]
    payload.setdefault("shift_id", "default")
    return payload


@application.post("/api/loss-close")
@application.post("/api/loss-closures")
@application.post("/api/shift-close")
@application.post("/api/close-shift")
@application.post("/api/closures")
def create_loss_close():
    try:
        payload = _closure_payload(request.get_json(silent=True))
        result = LOSS_CLOSE_BOOK.close_shift(**payload)
    except (ValueError, TypeError) as error:
        return jsonify(code="INVALID_LOSS_CLOSE", message="减损结案参数无法识别", detail=str(error)), 400
    except LossCloseError as error:
        return jsonify(code="LOSS_CLOSE_CONFLICT", message="该班结案已存在且内容不一致", detail=str(error)), 409
    return jsonify(result)


@application.post("/api/shifts/<shift_id>/close")
@application.post("/api/shifts/<shift_id>/loss-close")
def close_named_shift(shift_id):
    body = request.get_json(silent=True)
    if body is None:
        body = {}
    if not isinstance(body, dict):
        return jsonify(code="INVALID_LOSS_CLOSE_PAYLOAD", message="结案内容必须是 JSON 对象"), 400
    body = {**body, "shift_id": shift_id}
    try:
        payload = _closure_payload(body)
        result = LOSS_CLOSE_BOOK.close_shift(**payload)
    except (ValueError, TypeError) as error:
        return jsonify(code="INVALID_LOSS_CLOSE", message="减损结案参数无法识别", detail=str(error)), 400
    except LossCloseError as error:
        return jsonify(code="LOSS_CLOSE_CONFLICT", message="该班结案已存在且内容不一致", detail=str(error)), 409
    return jsonify(result)


@application.get("/api/loss-close/<shift_id>")
@application.get("/api/loss-closures/<shift_id>")
@application.get("/api/shifts/<shift_id>/close")
def get_loss_close(shift_id):
    try:
        result = LOSS_CLOSE_BOOK.get_close(shift_id)
    except LossCloseError:
        return jsonify(code="LOSS_CLOSE_NOT_FOUND", message="找不到该班结案"), 404
    return jsonify(result)


@application.post("/api/loss-close/<shift_id>/supplement")
@application.post("/api/loss-closures/<shift_id>/supplement")
@application.post("/api/shifts/<shift_id>/supplement")
def supplement_loss_close(shift_id):
    body = request.get_json(silent=True)
    if body is None:
        body = {}
    if not isinstance(body, dict):
        return jsonify(code="INVALID_SUPPLEMENT", message="补证内容必须是 JSON 对象"), 400
    try:
        result = LOSS_CLOSE_BOOK.supplement(shift_id, **body)
    except VersionSwitchError as error:
        original = LOSS_CLOSE_BOOK.get_close(shift_id) if shift_id in LOSS_CLOSE_BOOK.shifts else None
        return jsonify(code="SUPPLEMENT_VERSION_FAILED", message="补证版本切换失败，已保留原结案",
                       detail=str(error), original=original), 409
    except (ValueError, TypeError) as error:
        return jsonify(code="INVALID_SUPPLEMENT", message="补证参数无法识别", detail=str(error)), 400
    return jsonify(result)


@application.errorhandler(RequestEntityTooLarge)
def request_too_large(_error):
    return jsonify(code="REQUEST_TOO_LARGE", message="请求内容超出 8 KiB"), 413


def main():
    parser = argparse.ArgumentParser(description="烘焙当日减损结算")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="执行本地样例并输出业务证据")
    evaluate.add_argument("--capacity", type=int)
    evaluate.add_argument("--output", type=Path)
    serve = commands.add_parser("serve", help="启动浏览服务")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "serve":
        from waitress import serve as serve_wsgi
        initial_snapshot()
        serve_wsgi(application, host="0.0.0.0", port=args.port)
        return
    try:
        capacity = parse_capacity(args.capacity) if args.capacity is not None else None
    except ValueError as error:
        parser.error(str(error))
    output = json.dumps(snapshot(capacity), ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from .drawer_close import loss_close
    return getattr(loss_close, name)
