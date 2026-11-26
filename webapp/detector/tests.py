import json

from django.test import SimpleTestCase
from django.urls import reverse

from . import services

LIBRARY_STYLE = '''def _quote(value, safe="/"):
    """Return value quoted for use in a URL path segment."""
    if not isinstance(value, str):
        value = str(value)
    parts = []
    for ch in value:
        if ch.isalnum() or ch in safe:
            parts.append(ch)
        else:
            parts.append("%%%02X" % ord(ch))
    return "".join(parts)
'''


class AnalyzeTests(SimpleTestCase):
    def test_held_out_examples_are_classified_correctly(self):
        for ex in services.examples():
            r = services.analyze(ex["code"])
            self.assertEqual(r["label"], ex["truth"], ex["label"])
            self.assertTrue(r["in_domain"], ex["label"])
            self.assertTrue(0.0 <= r["prob_ai"] <= 1.0)
            self.assertTrue(r["tokens"])

    def test_library_code_is_flagged_out_of_domain(self):
        self.assertFalse(services.analyze(LIBRARY_STYLE)["in_domain"])


class ViewTests(SimpleTestCase):
    def test_index_renders(self):
        res = self.client.get(reverse("index"))
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, "AI Code Detector")

    def test_form_post_shows_verdict(self):
        code = services.examples()[0]["code"]
        res = self.client.post(reverse("index"), {"code": code})
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, "Likely human-written")

    def test_form_rejects_empty_code(self):
        res = self.client.post(reverse("index"), {"code": "   "})
        self.assertEqual(res.status_code, 400)

    def test_api_predict(self):
        code = services.examples()[1]["code"]
        res = self.client.post(reverse("api_predict"), json.dumps({"code": code}), content_type="application/json")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["label"], "AI")
        self.assertIn("in_domain", body)

    def test_api_rejects_bad_input(self):
        url = reverse("api_predict")
        self.assertEqual(self.client.post(url, "not json", content_type="application/json").status_code, 400)
        self.assertEqual(self.client.post(url, json.dumps({"code": ""}), content_type="application/json").status_code, 400)
        too_long = "x" * 20_001
        self.assertEqual(self.client.post(url, json.dumps({"code": too_long}), content_type="application/json").status_code, 400)
        self.assertEqual(self.client.get(url).status_code, 405)

    def test_health(self):
        res = self.client.get(reverse("health"))
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")
