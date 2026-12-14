"""Sending account email: Brevo's HTTPS API when configured (works where SMTP
ports are blocked), else SMTP, else nothing. Mirrors the Go backend's sender."""

from __future__ import annotations

import html
import smtplib
from email.message import EmailMessage

import httpx
from django.conf import settings

BREVO_URL = "https://api.brevo.com/v3/smtp/email"


class MailError(Exception):
    pass


def _sender() -> str:
    return str(settings.SMTP_FROM or settings.SMTP_USERNAME)


def mail_configured() -> bool:
    return bool((settings.BREVO_API_KEY and _sender()) or settings.SMTP_ADDR)


def send_mail(to: str, subject: str, text: str, html_body: str) -> None:
    """Raises MailError when the message could not be handed over."""
    sender = _sender()
    if settings.BREVO_API_KEY and sender:
        message: dict[str, object] = {
            "sender": {"name": "Crossread", "email": sender},
            "to": [{"email": to}],
            "subject": subject,
            "textContent": text,
        }
        if html_body:
            message["htmlContent"] = html_body
        try:
            response = httpx.post(
                BREVO_URL,
                json=message,
                headers={"api-key": str(settings.BREVO_API_KEY), "accept": "application/json"},
                timeout=15,
            )
        except httpx.HTTPError as exc:
            raise MailError(f"brevo send: {exc}") from exc
        if response.status_code >= 300:
            raise MailError(f"brevo send: {response.status_code}: {response.text[:200]}")
        return

    host, _, port = str(settings.SMTP_ADDR).rpartition(":")
    msg = EmailMessage()
    msg["From"] = f"Crossread <{sender}>"
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(text)
    if html_body:
        msg.add_alternative(html_body, subtype="html")
    try:
        with smtplib.SMTP(host, int(port), timeout=20) as smtp:
            smtp.ehlo()
            if smtp.has_extn("starttls"):  # as Go's smtp.SendMail does
                smtp.starttls()
            if settings.SMTP_USERNAME:
                smtp.login(str(settings.SMTP_USERNAME), str(settings.SMTP_PASSWORD))
            smtp.send_message(msg)
    except (OSError, smtplib.SMTPException, ValueError) as exc:
        raise MailError(f"smtp send: {exc}") from exc


# Tables and inline styles because email clients ignore most CSS; the logo is a
# PNG because many clients block SVG. Byte-for-byte the Go template.
_TEMPLATE = """<!doctype html>
<html><body style="margin:0;background:#f4f1ec">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f4f1ec;padding:32px 12px;font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif">
<tr><td align="center">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:480px;background:#ffffff;border:1px solid #e6e0d6;border-radius:14px">
<tr><td style="padding:28px 32px 0">
<img src="{origin}/apple-touch-icon.png" width="36" height="36" alt="" style="vertical-align:middle;border-radius:9px">
<span style="vertical-align:middle;margin-left:10px;font-size:17px;font-weight:600;color:#1c1915">Crossread</span>
</td></tr>
<tr><td style="padding:24px 32px 0">
<h1 style="margin:0 0 10px;font-size:20px;line-height:1.3;color:#1c1915">{heading}</h1>
<p style="margin:0;font-size:15px;line-height:1.55;color:#4a443c">{intro}</p>
</td></tr>
<tr><td style="padding:24px 32px">
<a href="{link}" style="display:inline-block;background:#c4560f;color:#ffffff;text-decoration:none;font-weight:600;font-size:15px;padding:12px 24px;border-radius:9px">{button}</a>
</td></tr>
<tr><td style="padding:0 32px 28px;font-size:13px;line-height:1.55;color:#7a7268">
<p style="margin:0 0 12px">{note}</p>
<p style="margin:0">Button not working? Paste this link into your browser:<br><a href="{link}" style="color:#7a7268;word-break:break-all">{link}</a></p>
</td></tr>
</table>
</td></tr>
</table>
</body></html>"""


def render_mail(*, origin: str, heading: str, intro: str, button: str, link: str, note: str) -> str:
    fields = {"origin": origin, "heading": heading, "intro": intro, "button": button}
    fields |= {"link": link, "note": note}
    return _TEMPLATE.format(**{k: html.escape(v) for k, v in fields.items()})
