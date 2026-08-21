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
    """
    MES（制造执行系统）配置类，用于存储MES系统的连接和操作相关配置参数。
    支持HTTP和RabbitMQ两种通信模式。
    """
    enabled: bool = False
    mode: str = "http"  # http | rabbitmq，指定通信模式
    camera_id: str = ""  # 相机ID标识

    # HTTP相关配置
    endpoint: str = ""  # HTTP服务端点URL
    timeout_s: float = 2.0  # HTTP请求超时时间（秒）
    retry_count: int = 1  # HTTP请求失败时的重试次数
    retry_interval_s: float = 0.2  # HTTP请求重试间隔时间（秒）
    auth_token: str = ""  # HTTP认证令牌
    verify_ssl: bool = True  # 是否验证SSL证书
    headers: Dict[str, str] = field(default_factory=dict)  # 自定义HTTP请求头

    # RabbitMQ相关配置
    amqp_url: str = ""  # RabbitMQ连接URL
    exchange: str = ""  # RabbitMQ交换器名称
    exchange_type: str = "direct"  # RabbitMQ交换器类型
    routing_key: str = "aod.events"  # RabbitMQ路由键
    queue: str = ""  # RabbitMQ队列名称
    durable: bool = True  # 是否持久化队列
    persistent: bool = True  # 是否持久化消息
    heartbeat: int = 30  # RabbitMQ心跳间隔（秒）
    blocked_connection_timeout: float = 5.0  # 连接阻塞超时时间（秒）


class MESPublisher:
    def __init__(self, cfg: MESConfig) -> None:
        """
        初始化方法
        参数:
            cfg: MESConfig类型的配置对象，用于初始化实例的配置信息
        属性:
            self.cfg: 存储传入的配置对象
            self._rb_conn: 可选的任意类型属性，用于存储Redis连接对象，初始为None
            self._rb_channel: 可选的任意类型属性，用于存储Redis通道对象，初始为None
            self._rb_route: 元组类型，用于存储路由信息，包含三个空字符串的元组
        """
        self.cfg = cfg
        self._rb_conn: Optional[Any] = None  # Redis连接对象，初始为None
        self._rb_channel: Optional[Any] = None  # Redis通道对象，初始为None
        self._rb_route: Tuple[str, str, str] = ("", "", "")  # 路由信息元组，初始为三个空字符串


    def close(self) -> None:
        """
        关闭连接和通道的方法，确保资源被正确释放
        该方法会:
        1. 保存当前的通道和连接引用
        2. 将相关属性重置为None或默认值
        3. 尝试关闭通道(如果存在且已打开)
        4. 尝试关闭连接(如果存在且已打开)
        所有关闭操作都包含在try-except块中，确保即使关闭过程中出现异常也不会影响其他操作
        """
        ch = self._rb_channel  # 保存当前通道引用
        conn = self._rb_conn   # 保存当前连接引用
    # 重置相关属性为初始状态
        self._rb_channel = None
        self._rb_conn = None
        self._rb_route = ("", "", "")
        try:
        # 如果通道存在且已打开，则关闭通道
            if ch is not None and getattr(ch, "is_open", False):
                ch.close()
        except Exception:
            pass  # 忽略通道关闭时的任何异常
        try:
        # 如果连接存在且已打开，则关闭连接
            if conn is not None and getattr(conn, "is_open", False):
                conn.close()
        except Exception:
            pass  # 忽略连接关闭时的任何异常

    @property
    def is_enabled(self) -> bool:
        """
        检查当前配置是否启用
        返回值:
            bool: 如果配置启用则返回True，否则返回False
        """
        if not bool(self.cfg.enabled):
            return False
        mode = str(self.cfg.mode or "http").strip().lower()  # 获取模式，默认为"http"，并转换为小写
        if mode == "rabbitmq":
            return bool(self.cfg.amqp_url.strip())  # 如果模式是rabbitmq，检查amqp_url是否有效
        return bool(self.cfg.endpoint.strip())  # 对于其他模式，检查endpoint是否有效

    def publish_event(self, event: Any) -> bool:
        """
        发布事件的方法
        参数:
            event: 任意类型的事件对象，需要包含event属性
        返回:
            bool: 事件是否成功发布，如果功能未启用或发送失败则返回False
        """
    # 检查功能是否启用
        if not self.is_enabled:
            return False
    # 构建事件负载，将事件转换为字符串形式
        payload = {"event": str(event.event)}
    # 使用重试机制发送事件负载
        return self._send_with_retry(payload)

    def publish_payload(self, payload: Dict[str, Any]) -> bool:
        """
        发布消息载荷的方法
        参数:
            payload (Dict[str, Any]): 需要发布的消息载荷，是一个包含字符串键和任意值的字典
        返回:
            bool: 发布成功返回True，如果功能未启用则返回False
        该方法首先检查功能是否启用，如果未启用则直接返回False，
        如果功能已启用，则调用_send_with_retry方法尝试发送消息载荷
        """
        if not self.is_enabled:  # 检查功能是否启用
            return False
        return self._send_with_retry(payload)  # 调用带重试机制的发送方法

    def _send_with_retry(self, payload: Dict[str, Any]) -> bool:
        """
        带重试机制的消息发送函数
        Args:
            payload: 需要发送的消息内容，格式为字典
        Returns:
            bool: 发送成功返回True，失败返回False
        """
    # 为消息添加通用字段
        payload = self._with_common_fields(payload)
    # 获取重试次数配置，确保至少为0
        retries = max(0, int(self.cfg.retry_count))
    # 执行发送尝试，包括初始尝试和重试
        for attempt in range(retries + 1):
        # 尝试发送消息
            ok, err = self._send_once(payload)
            # print(f"send: \n{payload} \nok:\n{ok},\nerr:\n{err}")
        # 如果发送成功，立即返回True
            if ok:
                return True
        # 记录发送失败的警告日志
            LOGGER.warning(
                "MES push failed (attempt %d/%d, mode=%s): %s",
                attempt + 1,  # 当前尝试次数
                retries + 1,  # 总尝试次数
                str(self.cfg.mode),  # 当前模式
                err or "unknown",
            )
            if attempt < retries:
                time.sleep(max(0.0, float(self.cfg.retry_interval_s)))
        return False

    def _with_common_fields(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        为payload字典添加通用字段
        参数:
            self: 当前实例对象
            payload: 输入的字典数据，包含需要处理的字段
        返回:
            Dict[str, Any]: 处理后的字典，添加了camera_id字段（如果配置中存在且输出字典中还没有该字段）
        """
    # 创建payload字典的副本，避免修改原始数据
        out = dict(payload or {})
    # 从配置中获取camera_id，转换为字符串并去除首尾空格
        camera_id = str(self.cfg.camera_id or "").strip()
    # 如果camera_id非空且输出字典中还没有camera_id字段，则添加该字段
        if camera_id and "camera_id" not in out:
            out["camera_id"] = camera_id
        return out

    def _send_once(self, payload: Dict[str, Any]) -> Tuple[bool, str]:
        """
        发送数据的核心方法，根据配置的模式选择不同的发送方式
        参数:
            payload: Dict[str, Any] - 需要发送的数据字典
        返回:
            Tuple[bool, str] - 发送结果的状态信息和消息
        """
    # 获取配置的模式，默认为"http"，并转换为小写字符串
        mode = str(self.cfg.mode or "http").strip().lower()
    # 如果模式是"rabbitmq"，则使用RabbitMQ发送
        if mode == "rabbitmq":
            return self._publish_rabbitmq(payload)
    # 默认使用HTTP POST方式发送
        return self._post_http(payload)

    def _post_http(self, payload: Dict[str, Any]) -> Tuple[bool, str]:
        """
        发送HTTP POST请求的内部方法
        Args:
            payload (Dict[str, Any]): 要发送的请求体数据，字典格式
        Returns:
            Tuple[bool, str]: 返回一个元组，第一个元素表示请求是否成功，第二个元素是错误信息（如果失败）
        """
    # 设置请求头，指定内容类型为JSON
        headers = {"Content-Type": "application/json"}
    # 如果配置中存在额外的请求头，则合并到当前请求头
        headers.update(dict(self.cfg.headers or {}))
    # 如果配置中存在认证令牌，则添加到请求头中
        if self.cfg.auth_token:
            headers["Authorization"] = "Bearer {0}".format(self.cfg.auth_token)

    # 检查是否可以使用requests库
        if requests is not None:
            try:
            # 使用requests库发送POST请求
                resp = requests.post(
                    self.cfg.endpoint,  # 请求的URL
                    json=payload,      # 请求体数据
                    headers=headers,   # 请求头
                    timeout=float(self.cfg.timeout_s),  # 请求超时时间
                    verify=bool(self.cfg.verify_ssl),  # 是否验证SSL证书
                )
            # 检查响应状态码是否在200-299范围内
                if 200 <= int(resp.status_code) < 300:
                    return True, ""  # 请求成功，返回True和空错误信息
            # 请求失败，返回状态码和响应文本的前200个字符
                return False, "HTTP {0} {1}".format(resp.status_code, resp.text[:200])
            except Exception as exc:
            # 捕获并返回异常信息
                return False, str(exc)

    # 如果requests库不可用，则使用urllib库发送请求
        try:
        # 将请求体数据转换为JSON格式的字节流
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        # 创建HTTP请求对象
            req = urllib.request.Request(self.cfg.endpoint, data=data, headers=headers, method="POST")
        # 发送请求并获取响应
            with urllib.request.urlopen(req, timeout=float(self.cfg.timeout_s)) as resp:  # nosec B310
            # 获取响应状态码，默认为200
                code = getattr(resp, "status", 200)
            # 检查响应状态码是否在200-299范围内
                if 200 <= int(code) < 300:
                    return True, ""  # 请求成功，返回True和空错误信息
            # 请求失败，返回状态码
                return False, "HTTP {0}".format(code)
        except urllib.error.HTTPError as exc:
        # 捕获HTTP错误并返回错误码
            return False, "HTTP {0}".format(exc.code)
        except Exception as exc:
        # 捕获并返回其他异常信息
            return False, str(exc)

    def _publish_rabbitmq(self, payload: Dict[str, Any]) -> Tuple[bool, str]:
        """
        发布消息到RabbitMQ队列
        参数:
            payload: 要发布的消息内容，字典格式
        返回:
            Tuple[bool, str]: 元组，第一个元素表示是否成功，第二个元素是错误信息(如果失败)
        """
        # 检查pika库是否已安装
        if pika is None:
            return False, "pika is not installed. Please install dependency 'pika'."
        # 检查RabbitMQ的AMQP URL是否配置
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
