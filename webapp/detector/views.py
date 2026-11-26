import json

from django.conf import settings
from django.http import HttpRequest, JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from . import services


def _validate(code: str) -> str | None:
    if not code or not code.strip():
        return "Please paste some code."
    if len(code) > settings.DETECTOR_MAX_CHARS:
        return f"Code is too long ({len(code):,} characters). The limit is {settings.DETECTOR_MAX_CHARS:,}."
    return None


@require_http_methods(["GET", "POST"])
def index(request: HttpRequest):
    ctx = {"examples": services.examples(), "info": services.model_info(), "code": ""}
    if request.method == "POST":
        code = request.POST.get("code", "")
        ctx["code"] = code
        error = _validate(code)
        if error:
            ctx["error"] = error
            return render(request, "detector/index.html", ctx, status=400)
        result = services.analyze(code)
        result["percent_ai"] = round(result["prob_ai"] * 100, 1)
        result["percent_human"] = round(100 - result["percent_ai"], 1)
        top = max((abs(t["contribution"]) for t in result["tokens"]), default=1) or 1
        for t in result["tokens"]:
            t["width"] = max(2, round(abs(t["contribution"]) / top * 100))
        ctx["result"] = result
    return render(request, "detector/index.html", ctx)


@csrf_exempt  # stateless JSON API: no cookies or session involved
@require_POST
def api_predict(request: HttpRequest):
    try:
        payload = json.loads(request.body or b"{}")
    except json.JSONDecodeError:
        return JsonResponse({"error": "Body must be JSON: {\"code\": \"...\"}"}, status=400)
    code = payload.get("code", "") if isinstance(payload, dict) else ""
    error = _validate(code if isinstance(code, str) else "")
    if error:
        return JsonResponse({"error": error}, status=400)
    return JsonResponse(services.analyze(code))


@require_GET
def health(request: HttpRequest):
    return JsonResponse({"status": "ok", "model": services.model_info()})
