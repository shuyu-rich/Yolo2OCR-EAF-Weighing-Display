"""
@file: rabbitmq_publisher.py
@time: 2026/08/15
@desc: RabbitMQ消息发布器 - 支持MES事件和事件帧图片发送
"""

import json
import base64
import time
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

import pika
from pika.exceptions import AMQPConnectionError, ChannelError

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s'
)
logger = logging.getLogger(__name__)


class RabbitMQPublisher:
    """
    RabbitMQ消息发布器

    支持：
    1. MES事件消息发布
    2. 事件帧图片消息发布（含base64编码）
    3. 连接重试机制
    4. 心跳保活
    """

    def __init__(self, config: Dict[str, Any]):
        """
        初始化RabbitMQ发布器

        Args:
            config: 配置字典，包含rabbitmq连接参数
        """
        self.config = config
        self._connection = None
        self._channel = None
        self._is_connected = False

        # 从配置中读取参数
        rabbitmq_config = config.get("rabbitmq", {})
        self.amqp_url = rabbitmq_config.get("amqp_url", "amqp://localhost:5672")
        self.exchange = rabbitmq_config.get("exchange", "")
        self.exchange_type = rabbitmq_config.get("exchange_type", "direct")
        self.routing_key = rabbitmq_config.get("routing_key", "")
        self.queue = rabbitmq_config.get("queue", "")
        self.durable = rabbitmq_config.get("durable", True)
        self.persistent = rabbitmq_config.get("persistent", True)
        self.heartbeat = rabbitmq_config.get("heartbeat", 30)
        self.blocked_connection_timeout = rabbitmq_config.get("blocked_connection_timeout", 5.0)
        self.camera_id = config.get("camera_id", "cam_unknown")

        # 重试参数
        self.max_retries = config.get("retry_count", 3)
        self.retry_interval = config.get("retry_interval_s", 1.0)

        # 统计信息
        self.stats = {
            "published": 0,
            "failed": 0,
            "reconnected": 0
        }

        logger.info(f"RabbitMQ publisher initialized: exchange={self.exchange}, "
                    f"routing_key={self.routing_key}, camera_id={self.camera_id}")

    def connect(self) -> bool:
        """
        建立RabbitMQ连接

        Returns:
            bool: 连接成功返回True
        """
        if self._is_connected and self._connection and self._connection.is_open:
            return True

        try:
            # 解析AMQP URL
            parameters = pika.URLParameters(self.amqp_url)

            # 设置心跳和超时
            parameters.heartbeat = self.heartbeat
            parameters.blocked_connection_timeout = self.blocked_connection_timeout

            # 建立连接
            self._connection = pika.BlockingConnection(parameters)
            self._channel = self._connection.channel()

            # 声明交换机
            if self.exchange:
                self._channel.exchange_declare(
                    exchange=self.exchange,
                    exchange_type=self.exchange_type,
                    durable=self.durable
                )
                logger.debug(f"Exchange declared: {self.exchange}")

            # 如果有队列，声明队列并绑定
            if self.queue:
                self._channel.queue_declare(
                    queue=self.queue,
                    durable=self.durable
                )
                if self.exchange:
                    self._channel.queue_bind(
                        queue=self.queue,
                        exchange=self.exchange,
                        routing_key=self.routing_key
                    )
                logger.debug(f"Queue declared: {self.queue}")

            self._is_connected = True
            logger.info("RabbitMQ connection established successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to connect to RabbitMQ: {e}")
            self._is_connected = False
            return False

    def disconnect(self):
        """关闭RabbitMQ连接"""
        try:
            if self._channel and self._channel.is_open:
                self._channel.close()
            if self._connection and self._connection.is_open:
                self._connection.close()
        except Exception as e:
            logger.warning(f"Error while disconnecting: {e}")
        finally:
            self._is_connected = False
            self._connection = None
            self._channel = None

    def reconnect(self) -> bool:
        """
        重新连接RabbitMQ

        Returns:
            bool: 重连成功返回True
        """
        logger.info("Attempting to reconnect to RabbitMQ...")
        self.disconnect()
        self.stats["reconnected"] += 1

        for attempt in range(self.max_retries):
            try:
                time.sleep(self.retry_interval)
                if self.connect():
                    logger.info(f"Reconnected successfully (attempt {attempt + 1})")
                    return True
            except Exception as e:
                logger.warning(f"Reconnect attempt {attempt + 1} failed: {e}")

        return False

    def _ensure_connection(self) -> bool:
        """确保连接有效，如果断开则尝试重连"""
        if self._is_connected and self._connection and self._connection.is_open:
            return True

        logger.warning("Connection lost, attempting to reconnect...")
        return self.reconnect()

    def publish(self,
                message: Dict[str, Any],
                routing_key: Optional[str] = None,
                exchange: Optional[str] = None,
                headers: Optional[Dict[str, Any]] = None) -> bool:
        """
        发布消息到RabbitMQ

        Args:
            message: 要发送的消息字典
            routing_key: 路由键，如果不指定则使用配置中的
            exchange: 交换机，如果不指定则使用配置中的
            headers: 消息头

        Returns:
            bool: 发送成功返回True
        """
        # 确保连接有效
        if not self._ensure_connection():
            logger.error("Cannot publish: no valid connection")
            self.stats["failed"] += 1
            return False

        try:
            # 准备消息
            routing_key = routing_key or self.routing_key
            exchange = exchange or self.exchange

            # 序列化消息
            body = json.dumps(message, ensure_ascii=False, default=str)

            # 构建消息属性
            properties = pika.BasicProperties(
                delivery_mode=2 if self.persistent else 1,  # 2 = 持久化
                content_type="application/json",
                timestamp=int(time.time()),
                headers=headers or {}
            )

            # 发布消息
            self._channel.basic_publish(
                exchange=exchange,
                routing_key=routing_key,
                body=body.encode('utf-8'),
                properties=properties,
                mandatory=False  # 找不到路由时不返回
            )

            self.stats["published"] += 1
            logger.debug(f"Message published: routing_key={routing_key}, "
                         f"exchange={exchange}, size={len(body)}")
            return True

        except (AMQPConnectionError, ChannelError) as e:
            logger.error(f"RabbitMQ error while publishing: {e}")
            self._is_connected = False
            self.stats["failed"] += 1

            # 尝试重连并重发
            if self.reconnect():
                return self.publish(message, routing_key, exchange, headers)
            return False

        except Exception as e:
            logger.error(f"Unexpected error while publishing: {e}")
            self.stats["failed"] += 1
            return False

    def publish_mes_event(self, event_data: Dict[str, Any]) -> bool:
        """
        发布MES事件消息

        Args:
            event_data: 事件数据，包含:
                - event: 事件类型
                - device: 设备名称
                - weight: 重量值
                - time: 时间
                - camera_id: 相机ID

        Returns:
            bool: 发送成功返回True
        """
        # 构建MES消息格式
        message = {
            "device": event_data.get("device", self.camera_id),
            "event": event_data.get("event", ""),
            "weight": event_data.get("weight", 0.0),
            "time": event_data.get("time", datetime.now().isoformat()),
            "camera_id": self.camera_id,
            "timestamp": int(time.time())
        }

        # 添加额外字段
        for key in ["frame_idx", "track_id", "confidence"]:
            if key in event_data:
                message[key] = event_data[key]

        headers = {
            "message_type": "mes_event",
            "camera_id": self.camera_id,
            "event_type": message["event"]
        }

        return self.publish(message, headers=headers)

    def publish_event_frames(self,
                             event_data: Dict[str, Any],
                             images: List[Dict[str, Any]]) -> bool:
        """
        发布事件帧图片消息（含base64编码）

        Args:
            event_data: 事件信息
            images: 图片列表，每项包含:
                - frame_idx: 帧索引
                - image: 图像数据 (bytes)
                - timestamp: 时间戳

        Returns:
            bool: 发送成功返回True
        """
        # 构建消息
        message = {
            "type": "event_frames",
            "camera_id": self.camera_id,
            "event": event_data.get("event", ""),
            "frame_idx": event_data.get("frame_idx", 0),
            "timestamp": int(time.time()),
            "time": datetime.now().isoformat(),
            "frames": []
        }

        # 添加事件信息
        for key in ["weight", "track_id", "confidence", "lost_frames"]:
            if key in event_data:
                message[key] = event_data[key]

        # 编码图片
        for img_info in images:
            frame_data = {
                "frame_idx": img_info.get("frame_idx", 0),
                "timestamp": img_info.get("timestamp", time.time())
            }

            # 编码为base64
            if "image" in img_info:
                image_data = img_info["image"]
                if isinstance(image_data, bytes):
                    frame_data["image_b64"] = base64.b64encode(image_data).decode('utf-8')
                    frame_data["size"] = len(image_data)

            message["frames"].append(frame_data)

        headers = {
            "message_type": "event_frames",
            "camera_id": self.camera_id,
            "event": event_data.get("event", ""),
            "frame_count": len(images)
        }

        return self.publish(message, headers=headers)

    def get_stats(self) -> Dict[str, Any]:
        """获取发布统计信息"""
        return {
            **self.stats,
            "connected": self._is_connected,
            "camera_id": self.camera_id,
            "exchange": self.exchange,
            "routing_key": self.routing_key,
            "queue": self.queue
        }

    def __enter__(self):
        """上下文管理器入口"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.disconnect()


class LadleEventPublisher:
    """
    钢包事件发布器 - 专门用于钢包检测事件
    """

    def __init__(self, config: Dict[str, Any]):
        """
        初始化钢包事件发布器

        Args:
            config: 完整配置，包含mes和event_frames配置
        """
        self.config = config

        # MES发布器
        mes_config = config.get("mes", {})
        self.mes_publisher = RabbitMQPublisher(mes_config) if mes_config.get("enabled") else None

        # 事件帧发布器
        event_frames_config = config.get("output", {}).get("event_frames", {})
        self.frames_publisher = None
        if event_frames_config.get("enabled") and event_frames_config.get("send_rabbitmq"):
            rabbitmq_config = event_frames_config.get("rabbitmq", {})
            if rabbitmq_config.get("enabled", False):
                # 构建帧发布器配置
                frames_cfg = {
                    "rabbitmq": rabbitmq_config,
                    "camera_id": rabbitmq_config.get("camera_id", config.get("mes", {}).get("camera_id", "cam_unknown"))
                }
                self.frames_publisher = RabbitMQPublisher(frames_cfg)

        self.camera_id = config.get("mes", {}).get("camera_id", "cam_unknown")
        logger.info(f"LadleEventPublisher initialized: camera_id={self.camera_id}")

    def publish_event(self, event: Dict[str, Any]) -> bool:
        """
        发布钢包事件

        Args:
            event: 事件数据，包含:
                - event: 事件类型 (infeed_start/end, outfeed_start/end)
                - frame_idx: 帧索引
                - timestamp: 时间戳
                - track_id: 轨迹ID
                - confidence: 置信度
                - weight: 重量

        Returns:
            bool: 至少一个发布成功返回True
        """
        success = False

        # 构建事件数据
        event_data = {
            "camera_id": self.camera_id,
            **event
        }

        # 发布MES事件
        if self.mes_publisher:
            if self.mes_publisher.publish_mes_event(event_data):
                logger.info(f"MES event published: {event.get('event')} frame={event.get('frame_idx')}")
                success = True
            else:
                logger.warning(f"MES event publish failed: {event.get('event')}")

        return success

    def publish_event_frames(self,
                             event: Dict[str, Any],
                             frames: List[Dict[str, Any]]) -> bool:
        """
        发布事件帧图片

        Args:
            event: 事件信息
            frames: 帧图片列表

        Returns:
            bool: 发送成功返回True
        """
        if not self.frames_publisher:
            logger.debug("Event frames publisher not enabled")
            return False

        if not frames:
            logger.warning("No frames to publish")
            return False

        # 构建事件数据
        event_data = {
            "camera_id": self.camera_id,
            **event
        }

        # 发布
        result = self.frames_publisher.publish_event_frames(event_data, frames)
        if result:
            logger.info(f"Event frames published: {event.get('event')} frames={len(frames)}")
        else:
            logger.warning(f"Event frames publish failed: {event.get('event')}")

        return result

    def close(self):
        """关闭所有连接"""
        if self.mes_publisher:
            self.mes_publisher.disconnect()
        if self.frames_publisher:
            self.frames_publisher.disconnect()

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = {
            "camera_id": self.camera_id,
            "mes_publisher": self.mes_publisher.get_stats() if self.mes_publisher else None,
            "frames_publisher": self.frames_publisher.get_stats() if self.frames_publisher else None
        }
        return stats


# ============================================================
# 使用示例
# ============================================================

def load_config(config_path: str) -> Dict[str, Any]:
    """加载YAML配置文件"""
    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main():
    """示例：使用配置文件发送消息"""
    import argparse

    parser = argparse.ArgumentParser(description="RabbitMQ消息发布器测试")
    parser.add_argument("--config", default="code/config/ocr_config.yaml", help="配置文件路径")
    parser.add_argument("--event", choices=["infeed_start", "infeed_end", "outfeed_start", "outfeed_end"],
                        default="outfeed_start", help="事件类型")
    parser.add_argument("--frame", type=int, default=357, help="帧索引")
    parser.add_argument("--weight", type=float, default=16.55, help="重量")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 创建发布器
    publisher = LadleEventPublisher(config)

    try:
        # 构建测试事件
        event = {
            "event": args.event,
            "frame_idx": args.frame,
            "timestamp": time.time(),
            "track_id": 1,
            "confidence": 0.95,
            "weight": args.weight,
            "time": datetime.now().isoformat()
        }

        # 发布事件
        print(f"\n📤 Publishing event: {event['event']}")
        success = publisher.publish_event(event)
        print(f"Result: {'✅ Success' if success else '❌ Failed'}")

        # 如果有事件帧图片，也发布
        if args.event in ["infeed_start", "outfeed_start"]:
            # 模拟事件帧
            test_frames = [
                {"frame_idx": args.frame - 2, "timestamp": time.time() - 2, "image": b"test_image_data_1"},
                {"frame_idx": args.frame - 1, "timestamp": time.time() - 1, "image": b"test_image_data_2"},
                {"frame_idx": args.frame, "timestamp": time.time(), "image": b"test_image_data_3"},
            ]
            frames_success = publisher.publish_event_frames(event, test_frames)
            print(f"Event frames: {'✅ Success' if frames_success else '❌ Failed'}")

        # 打印统计
        print("\n📊 Statistics:")
        print(json.dumps(publisher.get_stats(), indent=2, ensure_ascii=False))

    finally:
        publisher.close()


if __name__ == "__main__":
    main()