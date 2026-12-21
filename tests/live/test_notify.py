import time

from hids.live.alerts import Alert
from hids.live.notify import Notifier

from tests.live.conftest import T0, WEB
from tests.live.fakes import Receiver

ALERT = Alert(7, "profile", "warning", WEB, "new exec: /bin/a", "evidence", 1, T0, T0, "open")


def test_sends_falco_format():
    receiver = Receiver()
    notifier = Notifier(receiver.url)
    notifier.send(ALERT)
    notifier.close()
    receiver.close()
    body, = receiver.bodies
    assert (body["rule"], body["priority"], body["time"]) == (
        "new exec: /bin/a", "Warning", T0.isoformat())
    assert body["output"] == "web: new exec: /bin/a | evidence"
    assert body["output_fields"]["container.name"] == "web"


def test_does_not_block():
    receiver = Receiver(delay=1.0)
    notifier = Notifier(receiver.url)
    started = time.monotonic()
    notifier.send(ALERT)
    assert time.monotonic() - started < 0.1
    notifier.close()
    receiver.close()


def test_retries_then_drops():
    receiver = Receiver(status=500)
    notifier = Notifier(receiver.url, retry_delay=0.01)
    notifier.send(ALERT)
    notifier.close()
    receiver.close()
    assert (len(receiver.bodies), notifier.dropped) == (4, 1)


def test_full_queue_drops_without_blocking():
    receiver = Receiver(delay=0.5)
    notifier = Notifier(receiver.url, queue_size=1)
    for _ in range(5):
        notifier.send(ALERT)
    assert notifier.dropped >= 3
    notifier.close()
    receiver.close()


def test_without_url_does_nothing():
    notifier = Notifier(None)
    notifier.send(ALERT)
    notifier.close()
    assert notifier.dropped == 0
