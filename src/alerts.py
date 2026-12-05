import os
import smtplib
from email.message import EmailMessage


def send(subject, body):
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = os.environ["MAIL_USER"]
    msg["To"] = os.environ["MAIL_TO"]
    msg.set_content(body)
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
        server.starttls()
        server.login(os.environ["MAIL_USER"], os.environ["MAIL_PASS"])
        server.send_message(msg)
