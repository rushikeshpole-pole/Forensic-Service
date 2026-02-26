from __future__ import annotations
import json
import logging
import os
import queue
import threading
from typing import Optional

import pika
import pika.exceptions

logger = logging.getLogger(__name__)

# Queue names must match what NestJS ProcessPublisher creates
IMAGES_QUEUE = os.environ.get("IMAGES_QUEUE", "forensic.images")
VIDEOS_QUEUE = os.environ.get("VIDEOS_QUEUE", "forensic.videos")
# Exchange name must match NestJS RMQ_FORENSIC.EXCHANGE (was wrong: forensic.events)
STATUS_EXCHANGE = os.environ.get("STATUS_EXCHANGE", "forensic")
STATUS_ROUTING_KEY = os.environ.get("STATUS_ROUTING_KEY", "forensic.status.update")

# Internal task queue between IO thread and GPU thread
# maxsize=2: holds at most 1 task being processed + 1 prefetched
_task_queue: queue.Queue = queue.Queue(maxsize=2)


class ForensicWorker:
    """
    RabbitMQ consumer using pika SelectConnection (async IO) with a
    separate GPU worker thread.

    DESIGN:
    - IO Thread:  pika event loop. Receives messages from forensic.images
                  and forensic.videos queues, puts them on _task_queue,
                  ACKs immediately after enqueue.
    - GPU Thread: Pulls tasks from _task_queue, runs inference pipeline.
    - prefetch_count=1 ensures only 1 message unacked at a time per queue.
    - ACK BEFORE processing so broker does not redeliver on long GPU tasks.
    """

    def __init__(self, models, qdrant, mongodb, redis_client):
        self._models = models
        self._qdrant = qdrant
        self._mongodb = mongodb
        self._redis = redis_client

        self._connection: Optional[pika.SelectConnection] = None
        self._channel = None
        self._stopping = False
        self._reconnect_delay = 5

    # ------------------------------------------------------------------
    # Status publisher (called from GPU thread)
    # ------------------------------------------------------------------

    def _publish_status(self, status_dict: dict) -> None:
        """
        Publish status update to RabbitMQ forensic exchange.
        Best-effort: logs warning on failure but does not raise.
        Uses a separate blocking connection to avoid threading issues.
        """
        try:
            params = pika.URLParameters(os.environ["RABBITMQ_URL"])
            conn = pika.BlockingConnection(params)
            ch = conn.channel()
            ch.exchange_declare(
                exchange=STATUS_EXCHANGE,
                exchange_type="topic",
                durable=True,
                passive=False,
            )
            ch.basic_publish(
                exchange=STATUS_EXCHANGE,
                routing_key=STATUS_ROUTING_KEY,
                body=json.dumps(status_dict),
                properties=pika.BasicProperties(
                    content_type="application/json",
                    delivery_mode=2,
                ),
            )
            conn.close()
        except Exception as e:
            logger.warning(f"Could not publish status: {e}")

    # ------------------------------------------------------------------
    # GPU worker thread
    # ------------------------------------------------------------------

    def _gpu_worker_thread(self) -> None:
        from pipeline.process_image import process_image
        from pipeline.process_video import process_video

        logger.info("GPU worker thread started")

        while not self._stopping:
            try:
                task = _task_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                file_type = task.get("file_type", "image").lower()
                logger.info(
                    f"GPU processing task_id={task['task_id']} "
                    f"media_id={task['media_id']} type={file_type}"
                )

                if file_type == "video":
                    process_video(
                        task=task,
                        models=self._models,
                        qdrant=self._qdrant,
                        mongodb=self._mongodb,
                        redis_client=self._redis,
                        status_pub=self._publish_status,
                    )
                else:
                    process_image(
                        task=task,
                        models=self._models,
                        qdrant=self._qdrant,
                        mongodb=self._mongodb,
                        status_pub=self._publish_status,
                    )

            except Exception as e:
                logger.exception(f"Unexpected error in GPU thread: {e}")
            finally:
                _task_queue.task_done()

    # ------------------------------------------------------------------
    # pika SelectConnection callbacks
    # ------------------------------------------------------------------

    def _on_connection_open(self, connection) -> None:
        logger.info("RabbitMQ connection opened")
        self._connection = connection
        connection.channel(on_open_callback=self._on_channel_open)

    def _on_connection_open_error(self, connection, err) -> None:
        logger.error(f"Connection open error: {err}. Retrying in {self._reconnect_delay}s")
        connection.ioloop.call_later(self._reconnect_delay, self._reconnect)

    def _on_connection_closed(self, connection, reason) -> None:
        self._channel = None
        if not self._stopping:
            logger.warning(f"Connection closed: {reason}. Reconnecting in {self._reconnect_delay}s")
            connection.ioloop.call_later(self._reconnect_delay, self._reconnect)

    def _on_channel_open(self, channel) -> None:
        logger.info("Channel opened")
        self._channel = channel
        channel.add_on_close_callback(self._on_channel_closed)

        # Declare status exchange
        channel.exchange_declare(
            exchange=STATUS_EXCHANGE,
            exchange_type="topic",
            durable=True,
        )

        # Declare forensic.images as quorum (must match NestJS assertion)
        channel.queue_declare(
            queue=IMAGES_QUEUE,
            durable=True,
            arguments={"x-queue-type": "quorum"},
            callback=self._on_images_queue_declared,
        )

    def _on_channel_closed(self, channel, reason) -> None:
        logger.warning(f"Channel closed: {reason}")

    def _on_images_queue_declared(self, frame) -> None:
        logger.info(f"Queue {IMAGES_QUEUE!r} declared.")
        # Chain: declare forensic.videos next
        self._channel.queue_declare(
            queue=VIDEOS_QUEUE,
            durable=True,
            arguments={"x-queue-type": "quorum"},
            callback=self._on_videos_queue_declared,
        )

    def _on_videos_queue_declared(self, frame) -> None:
        logger.info(f"Queue {VIDEOS_QUEUE!r} declared.")
        # Both queues ready — set QoS and start consuming from both
        self._channel.basic_qos(prefetch_count=1)
        self._channel.basic_consume(
            queue=IMAGES_QUEUE,
            on_message_callback=self._on_message,
        )
        self._channel.basic_consume(
            queue=VIDEOS_QUEUE,
            on_message_callback=self._on_message,
        )
        logger.info(
            f"Consumer started on {IMAGES_QUEUE!r} and {VIDEOS_QUEUE!r}. "
            "Waiting for tasks..."
        )

    def _on_message(self, channel, method, properties, body) -> None:
        """
        Called by pika IO loop when a message arrives on either queue.
        ACKs immediately, then enqueues for GPU thread.
        """
        try:
            task = json.loads(body)
            logger.info(
                f"Received task: task_id={task.get('task_id')} "
                f"media_id={task.get('media_id')} type={task.get('file_type')}"
            )
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in message: {e}")
            channel.basic_ack(delivery_tag=method.delivery_tag)
            return

        # ACK immediately — broker won't redeliver even if GPU takes minutes
        channel.basic_ack(delivery_tag=method.delivery_tag)

        try:
            _task_queue.put(task, timeout=300)
        except queue.Full:
            logger.error(f"Task queue full after 300s, dropping task_id={task.get('task_id')}")

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _reconnect(self) -> None:
        logger.info("Attempting RabbitMQ reconnect...")
        self._connect()

    def _connect(self) -> None:
        params = pika.URLParameters(os.environ["RABBITMQ_URL"])
        params.heartbeat = 60
        params.blocked_connection_timeout = 300

        self._connection = pika.SelectConnection(
            parameters=params,
            on_open_callback=self._on_connection_open,
            on_open_error_callback=self._on_connection_open_error,
            on_close_callback=self._on_connection_closed,
        )

    def run(self) -> None:
        """Start GPU thread, connect to RabbitMQ, run IO loop."""
        gpu_thread = threading.Thread(
            target=self._gpu_worker_thread,
            daemon=True,
            name="gpu-worker",
        )
        gpu_thread.start()
        logger.info("GPU worker thread launched")

        self._connect()
        try:
            self._connection.ioloop.start()
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received, stopping...")
            self.stop()

    def stop(self) -> None:
        self._stopping = True
        if self._connection and not self._connection.is_closed:
            self._connection.close()
