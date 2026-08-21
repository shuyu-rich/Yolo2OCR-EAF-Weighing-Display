# V4 自包含版本：由 deploy/mes_publisher.py 整理而来，不依赖 deploy 项目。
from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

LOGGER = logging.getLogger(__name__)

try:
    import requests  # type: ignore
except Exception:  # pragma: no cover
    requests = None

try:
    import pika  # type: ignore
except Exception:  # pragma: no cover
    pika = None


@dataclass
class MESConfig:
    enabled: bool = False
    mode: str = "http"  # http | rabbitmq
    camera_id: str = ""

    # HTTP
    endpoint: str = ""
    timeout_s: float = 2.0
    retry_count: int = 1
    retry_interval_s: float = 0.2
    auth_token: str = ""
    verify_ssl: bool = True
    headers: Dict[str, str] = field(default_factory=dict)

    # RabbitMQ
    amqp_url: str = ""
    exchange: str = ""
    exchange_type: str = "direct"
    routing_key: str = "aod.events"
    queue: str = ""
    durable: bool = True
    persistent: bool = True
    heartbeat: int = 30
    blocked_connection_timeout: float = 5.0


class MESPublisher:
    def __init__(self, cfg: MESConfig) -> None:
        self.cfg = cfg
        self._rb_conn: Optional[Any] = None
        self._rb_channel: Optional[Any] = None
        self._rb_route: Tuple[str, str, str] = ("", "", "")

    def close(self) -> None:
        ch = self._rb_channel
        conn = self._rb_conn
        self._rb_channel = None
        self._rb_conn = None
        self._rb_route = ("", "", "")
        try:
            if ch is not None and getattr(ch, "is_open", False):
                ch.close()
        except Exception:
            pass
        try:
            if conn is not None and getattr(conn, "is_open", False):
                conn.close()
        except Exception:
            pass

    @property
    def is_enabled(self) -> bool:
        if not bool(self.cfg.enabled):
            return False
        mode = str(self.cfg.mode or "http").strip().lower()
        if mode == "rabbitmq":
            return bool(self.cfg.amqp_url.strip())
        return bool(self.cfg.endpoint.strip())

    def publish_event(self, event: Any) -> bool:
        if not self.is_enabled:
            return False
        payload = {"event": str(event.event)}
        return self._send_with_retry(payload)

    def publish_payload(self, payload: Dict[str, Any]) -> bool:
        if not self.is_enabled:
            return False
        return self._send_with_retry(payload)

    def _send_with_retry(self, payload: Dict[str, Any]) -> bool:
        payload = self._with_common_fields(payload)
        retries = max(0, int(self.cfg.retry_count))
        for attempt in range(retries + 1):
            ok, err = self._send_once(payload)
            if ok:
                return True
            LOGGER.warning(
                "MES push failed (attempt %d/%d, mode=%s): %s",
                attempt + 1,
                retries + 1,
                str(self.cfg.mode),
                err or "unknown",
            )
            if attempt < retries:
                time.sleep(max(0.0, float(self.cfg.retry_interval_s)))
        return False

    def _with_common_fields(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(payload or {})
        camera_id = str(self.cfg.camera_id or "").strip()
        if camera_id and "camera_id" not in out:
            out["camera_id"] = camera_id
        return out

    def _send_once(self, payload: Dict[str, Any]) -> Tuple[bool, str]:
        mode = str(self.cfg.mode or "http").strip().lower()
        if mode == "rabbitmq":
            return self._publish_rabbitmq(payload)
        return self._post_http(payload)

    def _post_http(self, payload: Dict[str, Any]) -> Tuple[bool, str]:
        headers = {"Content-Type": "application/json"}
        headers.update(dict(self.cfg.headers or {}))
        if self.cfg.auth_token:
            headers["Authorization"] = "Bearer {0}".format(self.cfg.auth_token)

        if requests is not None:
            try:
                resp = requests.post(
                    self.cfg.endpoint,
                    json=payload,
                    headers=headers,
                    timeout=float(self.cfg.timeout_s),
                    verify=bool(self.cfg.verify_ssl),
                )
                if 200 <= int(resp.status_code) < 300:
                    return True, ""
                return False, "HTTP {0} {1}".format(resp.status_code, resp.text[:200])
            except Exception as exc:
                return False, str(exc)

        try:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(self.cfg.endpoint, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=float(self.cfg.timeout_s)) as resp:  # nosec B310
                code = getattr(resp, "status", 200)
                if 200 <= int(code) < 300:
                    return True, ""
                return False, "HTTP {0}".format(code)
        except urllib.error.HTTPError as exc:
            return False, "HTTP {0}".format(exc.code)
        except Exception as exc:
            return False, str(exc)

    def _publish_rabbitmq(self, payload: Dict[str, Any]) -> Tuple[bool, str]:
        if pika is None:
            return False, "pika is not installed. Please install dependency 'pika'."
        if not self.cfg.amqp_url.strip():
            return False, "RabbitMQ amqp_url is empty."
        # Events are infrequent, so a fresh connection is safer than reusing a
        # socket that a broker, firewall, or gateway may have closed while idle.
        self.close()
        try:
            exchange = str(self.cfg.exchange or "").strip()
            queue = str(self.cfg.queue or "").strip()
            routing_key = str(self.cfg.routing_key or "").strip()
            if not routing_key and queue:
                routing_key = queue
            if not routing_key:
                routing_key = "aod.events"

            ok, err = self._ensure_rabbit_ready(exchange=exchange, queue=queue, routing_key=routing_key)
            if not ok:
                return False, err
            ch = self._rb_channel
            if ch is None:
                return False, "rabbitmq channel not ready"

            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            props = pika.BasicProperties(
                content_type="application/json",
                delivery_mode=2 if bool(self.cfg.persistent) else 1,
            )
            confirmed = ch.basic_publish(
                exchange=exchange,
                routing_key=routing_key,
                body=body,
                properties=props,
                mandatory=True,
            )
            if confirmed is False:
                return False, "RabbitMQ broker did not confirm the published message."
            return True, ""
        except Exception as exc:
            return False, str(exc)
        finally:
            self.close()

    def _ensure_rabbit_ready(self, *, exchange: str, queue: str, routing_key: str) -> Tuple[bool, str]:
        if pika is None:
            return False, "pika is not installed"
        else:
            route = (str(exchange), str(queue), str(routing_key))
            ch = self._rb_channel
            conn = self._rb_conn
            if conn is not None and ch is not None:
                if getattr(conn, "is_open", False) and getattr(ch, "is_open", False) and self._rb_route == route:
                    return True, ""
                self.close()

            try:
                params = pika.URLParameters(self.cfg.amqp_url)
                params.heartbeat = int(self.cfg.heartbeat)
                params.blocked_connection_timeout = float(self.cfg.blocked_connection_timeout)
                conn = pika.BlockingConnection(params)
                ch = conn.channel()
                ch.confirm_delivery()

                if exchange:
                    ch.exchange_declare(
                        exchange=exchange,
                        exchange_type=str(self.cfg.exchange_type or "direct"),
                        durable=bool(self.cfg.durable),
                    )
                if queue:
                    ch.queue_declare(queue=queue, durable=bool(self.cfg.durable))
                    if exchange:
                        ch.queue_bind(queue=queue, exchange=exchange, routing_key=routing_key)

                self._rb_conn = conn
                self._rb_channel = ch
                self._rb_route = route
                return True, ""
            except Exception as exc:
                self.close()
                return False, str(exc)
