
import json
import queue
import threading
import time

from websockets.sync.client import connect


class MarketWebSocketClient:

    def __init__(self, url):

        self.url = url

        self.messages = queue.Queue(maxsize=500)

        self.stop_event = threading.Event()

        self.thread = threading.Thread(
            target=self._run,
            daemon=True,
        )

        self.started = False

        self.connected = threading.Event()

        self.last_error = None

    def start(self):

        if self.started:
            return

        self.started = True
        self.thread.start()

    def _store_message(self, message):

        try:
            self.messages.put_nowait(message)

        except queue.Full:

            try:
                self.messages.get_nowait()
            except queue.Empty:
                pass

            try:
                self.messages.put_nowait(message)
            except queue.Full:
                pass

    def _run(self):

        while not self.stop_event.is_set():

            try:

                with connect(
                    self.url,
                    open_timeout=5,
                    close_timeout=2,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=2**20,
                ) as websocket:

                    self.connected.set()
                    self.last_error = None

                    while not self.stop_event.is_set():

                        raw_message = websocket.recv(
                            timeout=2
                        )

                        message = json.loads(raw_message)

                        self._store_message(message)

            except TimeoutError:
                continue

            except Exception as error:

                self.connected.clear()
                self.last_error = str(error)

                if not self.stop_event.is_set():
                    time.sleep(2)

        self.connected.clear()

    def get_messages(self):

        result = []

        while True:

            try:
                result.append(
                    self.messages.get_nowait()
                )

            except queue.Empty:
                break

        return result

    def is_connected(self):

        return self.connected.is_set()

    def stop(self):

        self.stop_event.set()

        if self.thread.is_alive():
            self.thread.join(timeout=3)
