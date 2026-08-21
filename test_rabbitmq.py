import json
import pika





def send_message(data):

    HOST = "172.20.1.1"
    PORT = 5672

    USERNAME = "mes"
    PASSWORD = "mes"
    VHOST = "/"

    QUEUE_NAME = "gradeWeightQueue"

    credentials = pika.PlainCredentials(
        username=USERNAME,
        password=PASSWORD
    )

    parameters = pika.ConnectionParameters(
        host=HOST,
        port=PORT,
        virtual_host=VHOST,
        credentials=credentials,
        heartbeat=60,
        blocked_connection_timeout=30,
    )

    connection = None

    try:
        print("正在连接 RabbitMQ...")

        connection = pika.BlockingConnection(parameters)

        print("RabbitMQ 连接成功")

        channel = connection.channel()

        # 队列已经由同事创建
        # passive=True：只检查，不创建、不修改
        channel.queue_declare(
            queue=QUEUE_NAME,
            passive=True
        )

        print(f"队列存在: {QUEUE_NAME}")

        # Python dict -> JSON
        message = json.dumps(
            data,
            ensure_ascii=False
        )

        body = message.encode("utf-8")

        print(f"消息大小: {len(body)} bytes")

        channel.basic_publish(
            exchange="",
            routing_key=QUEUE_NAME,
            body=body,
            properties=pika.BasicProperties(
                content_type="application/json",
                content_encoding="utf-8",
            )
        )

        print("=" * 60)
        print("消息发送成功")
        print("Queue:", QUEUE_NAME)
        print("消息:")
        print(message)
        print("=" * 60)

        return True

    except Exception as e:
        print("=" * 60)
        print("发送失败")
        print("异常类型:", type(e).__name__)
        print("异常信息:", e)
        print("=" * 60)

        return False

    finally:
        if connection is not None and not connection.is_closed:
            connection.close()
            print("RabbitMQ 连接已关闭")


def testdc3():
    connection = pika.BlockingConnection(
        pika.ConnectionParameters(
            host="172.20.1.2",
            port=5672,
            virtual_host="dc3",
            credentials=pika.PlainCredentials(
                "dc3",
                "dc3"
            )
        )
    )

    print("RabbitMQ 连接成功")

    channel = connection.channel()

    channel.queue_declare(
        queue="mes.event.gradeweight",
        passive=True
    )

    print("队列存在")

    connection.close()


import json
import sys
from pathlib import Path

import pika
import yaml

# ============================================================
# 配置文件
# ============================================================

YAML_PATH = Path(r"D:\Program\Yolo2OCR-EAF-Weighing-Display\code\config\check_mes1.yaml")

# ============================================================
# 测试消息
# ============================================================

TEST_MESSAGE = {
    "type": "event_frames",
    "event": "EMPTYREMOVED",
    "device": "出钢工位out_moniter",
    "weight": -0.16,
    "frame_idx": 4955,
    "time": "2026-08-20 13:11:54.428",
    "frame_count": 5,
    "frames": [
        {
            "index": 0,
            "local_time_iso": "2026-08-20T13:11:54+08:00",
            "file": "0000_event_f004951.jpg",
            "image_jpeg_b64": "base64图像"
        },
        {
            "index": 1,
            "local_time_iso": "2026-08-20T13:11:54+08:00",
            "file": "0001_event_f004952.jpg",
            "image_jpeg_b64": "base64图像"
        },
        {
            "index": 2,
            "local_time_iso": "2026-08-20T13:11:54+08:00",
            "file": "0002_event_f004953.jpg",
            "image_jpeg_b64": "base64图像"
        },
        {
            "index": 3,
            "local_time_iso": "2026-08-20T13:11:54+08:00",
            "file": "0003_event_f004954.jpg",
            "image_jpeg_b64": "base64图像"
        },
        {
            "index": 4,
            "local_time_iso": "2026-08-20T13:11:54+08:00",
            "file": "0004_event_f004955.jpg",
            "image_jpeg_b64": "base64图像"
        }
    ],
    "camera_id": "cam_XX_01"
}

# ============================================================
# 读取 YAML
# ============================================================

def load_rabbitmq_config(yaml_path: Path):
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"配置文件不存在: {yaml_path.resolve()}"
        )

    print(f"读取配置文件: {yaml_path.resolve()}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("YAML 配置格式错误")

    rabbitmq_config = (
        config
        .get("output", {})
        .get("event_frames", {})
        .get("rabbitmq", {})
    )

    if not rabbitmq_config:
        raise ValueError(
            "没有找到 output.event_frames.rabbitmq 配置"
        )

    return rabbitmq_config

# ============================================================
# RabbitMQ 测试
# ============================================================

def test_rabbitmq(rabbitmq_config, message):
    enabled = rabbitmq_config.get("enabled", False)

    if not enabled:
        raise RuntimeError(
            "RabbitMQ 配置 enabled=false，禁止发送"
        )

    amqp_url = rabbitmq_config["amqp_url"]
    exchange = rabbitmq_config["exchange"]
    exchange_type = rabbitmq_config["exchange_type"]
    routing_key = rabbitmq_config["routing_key"]
    queue_name = rabbitmq_config["queue"]
    durable = rabbitmq_config["durable"]
    persistent = rabbitmq_config["persistent"]
    heartbeat = rabbitmq_config["heartbeat"]
    blocked_connection_timeout = rabbitmq_config[
        "blocked_connection_timeout"
    ]

    print()
    print("=" * 70)
    print("RabbitMQ 配置信息")
    print("=" * 70)

    print(f"AMQP URL       : {amqp_url}")
    print(f"Exchange       : {exchange!r}")
    print(f"Exchange Type  : {exchange_type}")
    print(f"Routing Key    : {routing_key}")
    print(f"Queue          : {queue_name}")
    print(f"Durable        : {durable}")
    print(f"Persistent     : {persistent}")
    print(f"Heartbeat      : {heartbeat}")
    print(
        f"Blocked Timeout: "
        f"{blocked_connection_timeout}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # 建立连接
    # --------------------------------------------------------

    print("\n正在连接 RabbitMQ...")

    connection_parameters = pika.URLParameters(amqp_url)

    # YAML 中的连接参数覆盖默认值
    connection_parameters.heartbeat = heartbeat
    connection_parameters.blocked_connection_timeout = (
        blocked_connection_timeout
    )

    connection = pika.BlockingConnection(
        connection_parameters
    )

    print("RabbitMQ 连接成功")

    try:
        channel = connection.channel()

        # ----------------------------------------------------
        # 检查队列
        # ----------------------------------------------------

        print(
            f"\n正在检查队列: {queue_name}"
        )

        channel.queue_declare(
            queue=queue_name,
            passive=True
        )

        print(
            f"队列存在: {queue_name}"
        )

        # ----------------------------------------------------
        # 如果 exchange 不为空，则检查 exchange
        # ----------------------------------------------------

        if exchange:
            print(
                f"正在检查 Exchange: {exchange}"
            )

            channel.exchange_declare(
                exchange=exchange,
                exchange_type=exchange_type,
                passive=True
            )

            print(
                f"Exchange 存在: {exchange}"
            )

        # ----------------------------------------------------
        # JSON
        # ----------------------------------------------------

        json_message = json.dumps(
            message,
            ensure_ascii=False,
            separators=(",", ":")
        )

        body = json_message.encode("utf-8")

        print()
        print("=" * 70)
        print("准备发送消息")
        print("=" * 70)

        print(f"消息大小: {len(body)} bytes")
        print("消息内容:")
        print(
            json.dumps(
                message,
                ensure_ascii=False,
                indent=2
            )
        )

        print("=" * 70)

        # ----------------------------------------------------
        # 消息属性
        # ----------------------------------------------------

        properties = pika.BasicProperties(
            content_type="application/json",
            content_encoding="utf-8",
            delivery_mode=2 if persistent else 1,
        )

        # ----------------------------------------------------
        # 发送
        # ----------------------------------------------------

        print("\n正在发送消息...")

        channel.basic_publish(
            exchange=exchange,
            routing_key=routing_key,
            body=body,
            properties=properties,
        )

        print()
        print("=" * 70)
        print("✅ 消息发送成功")
        print("=" * 70)

        print(f"Exchange    : {exchange!r}")
        print(f"Routing Key : {routing_key}")
        print(f"Queue       : {queue_name}")
        print(f"Message Size: {len(body)} bytes")

        print("=" * 70)

    finally:
        connection.close()
        print("\nRabbitMQ 连接已关闭")

def loadyaml_send():
    try:
        rabbitmq_config = load_rabbitmq_config(
            YAML_PATH
        )

        test_rabbitmq(
            rabbitmq_config,
            TEST_MESSAGE
        )

    except pika.exceptions.AMQPConnectionError as e:
        print()
        print("=" * 70)
        print("❌ RabbitMQ 连接失败")
        print("=" * 70)
        print(e)
        sys.exit(1)

    except pika.exceptions.ChannelClosedByBroker as e:
        print()
        print("=" * 70)
        print("❌ RabbitMQ Broker 拒绝操作")
        print("=" * 70)
        print(e)
        sys.exit(1)

    except Exception as e:
        print()
        print("=" * 70)
        print("❌ 测试失败")
        print("=" * 70)
        print(type(e).__name__)
        print(e)
        sys.exit(1)



if __name__ == "__main__":

    num = input("选择发送地址：\n1、.1服务器\n2、.2服务器\n3、读取yaml文件发送\n")
    if num == "1":
        test_data = {
            "type": "event_frames",
            "event": "EMPTYREMOVED",
            "device": "出钢工位out_moniter",
            "weight": -0.16,
            "frame_idx": 4955,
            "time": "2026-08-20 13:11:54.428",
            "frame_count": 5,

            "frames": [
                {
                    "index": 0,
                    "local_time_iso": "2026-08-20T13:11:54+08:00",
                    "file": "0000_event_f004951.jpg",
                    "image_jpeg_b64": "base64图像"
                },
                {
                    "index": 1,
                    "local_time_iso": "2026-08-20T13:11:54+08:00",
                    "file": "0001_event_f004952.jpg",
                    "image_jpeg_b64": "base64图像"
                },
                {
                    "index": 2,
                    "local_time_iso": "2026-08-20T13:11:54+08:00",
                    "file": "0002_event_f004953.jpg",
                    "image_jpeg_b64": "base64图像"
                },
                {
                    "index": 3,
                    "local_time_iso": "2026-08-20T13:11:54+08:00",
                    "file": "0003_event_f004954.jpg",
                    "image_jpeg_b64": "base64图像"
                },
                {
                    "index": 4,
                    "local_time_iso": "2026-08-20T13:11:54+08:00",
                    "file": "0004_event_f004955.jpg",
                    "image_jpeg_b64": "base64图像"
                }
            ],

            "camera_id": "cam_XX_01"
        }

        send_message(test_data)
    elif num == "2":
        testdc3()

    elif num == "3":
        loadyaml_send()

    """
    运行结果：
    (ocr) PS D:\Program\Yolo2OCR-EAF-Weighing-Display\code> python .\test_rabbitmq.py                                       
    正在连接 RabbitMQ...                                                                                                    
    RabbitMQ 连接成功                                                                                                       
    队列存在: gradeWeightQueue                                                                                              
    消息大小: 858 bytes                                                                                                     
    ============================================================                                                            
    消息发送成功                                                                                                            
    Queue: gradeWeightQueue                                                                                                 
    消息:                                                                                                                   
    {"type": "event_frames", "event": "EMPTYREMOVED", "device": "出钢工位out_moniter", "weight": -0.16, "frame_idx": 4955, "time": "2026-08-20 13:11:54.428", "frame_count": 5, "frames": [{"index": 0, "local_time_iso": "2026-08-20T13:11:54+08:00", "file": "0000_event_f004951.jpg", "image_jpeg_b64": "base64图像"}, {"index": 1, "local_time_iso": "2026-08-20T13:11:54+08:00", "file": "0001_event_f004952.jpg", "image_jpeg_b64": "base64图像"}, {"index": 2, "local_time_iso": "2026-08-20T13:11:54+08:00", "file": "0002_event_f004953.jpg", "image_jpeg_b64": "base64图像"}, {"index": 3, "local_time_iso": "2026-08-20T13:11:54+08:00", "file": "0003_event_f004954.jpg", "image_jpeg_b64": "base64图像"}, {"index": 4, "local_time_iso": "2026-08-20T13:11:54+08:00", "file": "0004_event_f004955.jpg", "image_jpeg_b64": "base64图像"}], "camera_id": "cam_XX_01"}                                                                                                                    
    ============================================================                                                            
    RabbitMQ 连接已关闭 
    """