"""D.26 strict public schedule and announcement normalizers."""
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree as ET
import re,hashlib

UTC=timezone.utc


def millis(value):
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("missing timezone")
    return int(value.timestamp()*1000)


def ical_time(value,zone):
    if not re.fullmatch(r"\d{8}T\d{6}Z?",value):
        raise ValueError("date-only or malformed time")
    local=datetime.strptime(value.rstrip("Z"),"%Y%m%dT%H%M%S")
    if value.endswith("Z"):
        return millis(local.replace(tzinfo=UTC))
    if not zone:
        raise ValueError("floating time without zone")
    if zone in ("Eastern Standard Time","US/Eastern","US-Eastern"):
        zone="America/New_York"
    tz=ZoneInfo(zone)
    a=local.replace(tzinfo=tz)
    if a.utcoffset()!=a.replace(fold=1).utcoffset():
        raise ValueError("ambiguous or missing local hour")
    return millis(a)


def clean(text):
    return " ".join(text.split())


def calendars(payload):
    text=re.sub(r"\r?\n[ \t]","",payload.decode("utf-8-sig"))
    lines=text.strip().splitlines()
    if not lines or lines[0].strip()!="BEGIN:VCALENDAR" or lines[-1].strip()!="END:VCALENDAR":
        raise ValueError("incomplete calendar")
    stack=[]
    zone=None
    for line in lines:
        if not line.strip():
            continue
        key,sep,value=line.partition(":")
        if not sep:
            raise ValueError("malformed iCalendar property")
        prop,*params=key.split(";")
        prop=prop.upper()
        if prop=="BEGIN":
            stack.append(value)
            if value=="VEVENT":
                fields={}
            continue
        if prop=="END":
            if not stack or stack.pop()!=value:
                raise ValueError("broken component")
            if value=="VEVENT":
                title=clean(re.sub(r"\\([,;\\nN])",lambda m:" " if m[1].lower()=="n" else m[1],fields["SUMMARY"]))
                yield dict(uid=fields["UID"],title=title,scheduled=fields["DTSTART"],
                    published=None,status=fields.get("STATUS","CONFIRMED").upper(),
                    link=fields.get("URL",""),sequence=int(fields.get("SEQUENCE","0")),body="")
            continue
        if stack==["VCALENDAR"] and prop=="X-WR-TIMEZONE":
            zone=value
        if stack!=["VCALENDAR","VEVENT"]:
            continue
        if prop in ("RRULE","RECURRENCE-ID","RDATE","EXDATE"):
            raise ValueError("recurring event unsupported")
        if prop not in ("SUMMARY","UID","DTSTART","URL","STATUS","SEQUENCE"):
            continue
        if prop in fields:
            raise ValueError("duplicate event property")
        if prop=="DTSTART":
            tz=next((x.split("=",1)[1].strip('"') for x in params if x.upper().startswith("TZID=")),zone)
            value=ical_time(value,tz)
        fields[prop]=value
    if stack:
        raise ValueError("unclosed component")


def rss(payload):
    if b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper() or b"\0" in payload:
        raise ValueError("unsupported XML")
    root=ET.fromstring(payload)
    if root.tag!="rss":
        raise ValueError("expected RSS")
    for item in root.findall("./channel/item"):
        title=clean(item.findtext("title",""))
        link=item.findtext("link","").strip()
        uid=item.findtext("guid","").strip() or link
        publication=parsedate_to_datetime(item.findtext("pubDate",""))
        body=clean(item.findtext("description",""))
        yield dict(uid=uid,title=title,link=link,scheduled=None,published=millis(publication),
            status="PUBLISHED",sequence=0,body=hashlib.sha256(body.encode()).hexdigest())


def parse(payload,calendar):
    result={}
    for event in (calendars if calendar else rss)(payload):
        key=event["uid"].strip()
        if not key or not event["title"] or event["status"] not in ("CONFIRMED","TENTATIVE","CANCELLED","PUBLISHED"):
            raise ValueError("event without valid identity or status")
        if key in result and result[key]!=event:
            raise ValueError("ambiguous UID")
        result[key]=event
    if not result:
        raise ValueError("no events")
    return result
