"""Loopback-only test camera. Requires PyGObject + gst-rtsp-server and x264."""

import argparse
import os
import signal
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GstRtspServer", "1.0")
from gi.repository import GLib, Gst, GstRtspServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=0)
parser.add_argument("--sample", choices=("h264", "hevc"))
a = parser.parse_args()
Gst.init(None)
server = GstRtspServer.RTSPServer.new()
server.set_address("127.0.0.1")
server.set_service(str(a.port))
factory = GstRtspServer.RTSPMediaFactory.new()
factory.set_shared(True)
if a.sample:
    filename = (Path(os.environ["AIS_HOME"]) / (a.sample + ".mp4")).resolve(strict=True)
    codec = "h264" if a.sample == "h264" else "h265"
    factory.set_launch(
        f"( filesrc name=clip ! qtdemux name=demux demux.video_0 ! queue ! {codec}parse ! rtp{codec}pay name=pay0 pt=96 config-interval=1 )"
    )

    def configure(factory, media):
        media.get_element().get_by_name("clip").set_property("location", str(filename))

    factory.connect("media-configure", configure)
else:
    factory.set_launch(
        "( videotestsrc is-live=true pattern=ball ! video/x-raw,format=I420,width=640,height=360,framerate=10/1 ! "
        "x264enc tune=zerolatency speed-preset=ultrafast key-int-max=10 bitrate=600 ! h264parse ! "
        "rtph264pay name=pay0 pt=96 config-interval=1 )"
    )
server.get_mount_points().add_factory("/camera", factory)
if not server.attach(None):
    raise RuntimeError("cannot bind loopback")
loop = GLib.MainLoop()
for sig in (signal.SIGINT, signal.SIGTERM):
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, sig, lambda *_: loop.quit())
print(f"rtsp://127.0.0.1:{server.get_bound_port()}/camera", flush=True)
loop.run()
