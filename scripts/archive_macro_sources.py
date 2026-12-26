"""Manual public feed snapshots, independent from training and MT5."""
import argparse
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, HTTPRedirectHandler, build_opener

FEEDS={"bls":"https://www.bls.gov/schedule/news_release/bls.ics",
       "bea":"https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics",
       "speeches":"https://www.federalreserve.gov/feeds/speeches.xml",
       "eia":"https://www.eia.gov/rss/press_rss.xml",
       "fed":"https://www.federalreserve.gov/feeds/press_monetary.xml"}


CALENDARS={"bls","bea"}


def filename(name):
    if name in CALENDARS:
        return "calendar.ics"
    return "monetary.xml" if name=="fed" else name+".xml"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


def collect(name,base):
    url=FEEDS[name]
    request=Request(url,headers={"User-Agent":"NasdaqTradingLab/1.0"})
    with build_opener(NoRedirect()).open(request,timeout=30) as response:
        if response.geturl()!=url or response.status!=200:
            raise ValueError("unexpected feed response")
        payload=response.read(5000001)
        received=datetime.now(timezone.utc)
    return archive(name,payload,received,base)


def archive(name,payload,received,base):
    if name not in FEEDS or received.tzinfo is None or not payload or len(payload)>5000000:
        raise ValueError("invalid feed metadata")
    head=payload[:4096].lower()
    if b"<html" in head or (b"begin:vcalendar" if name in CALENDARS else b"<rss") not in head:
        raise ValueError("unexpected response format")
    received=received.astimezone(timezone.utc)
    folder=base/name/(received.strftime("%Y%m%dT%H%M%S%fZ_")+uuid.uuid4().hex)
    folder.mkdir(parents=True)
    file=folder/filename(name)
    file.write_bytes(payload)
    meta=dict(url=FEEDS[name],received_utc=received.isoformat(),sha256=hashlib.sha256(payload).hexdigest(),
              file=file.name,training_enabled=False)
    tmp=folder/"metadata.tmp"
    tmp.write_text(json.dumps(meta,indent=2),encoding="utf-8")
    tmp.replace(folder/"metadata.json")
    return folder


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",choices=FEEDS)
    name=parser.parse_args().source
    print(collect(name,Path("data/macro_snapshots")))
