import os
import struct
import zlib

import imageio
import numpy as np


COMPRESSION_TYPE_COLOR = {-1: "unknown", 0: "raw", 1: "png", 2: "jpeg"}
COMPRESSION_TYPE_DEPTH = {-1: "unknown", 0: "raw_ushort", 1: "zlib_ushort", 2: "occi_ushort"}


def _read_matrix4(file_handle):
    return np.asarray(struct.unpack("f" * 16, file_handle.read(16 * 4)), dtype=np.float32).reshape(4, 4)


def _read_int(file_handle):
    return struct.unpack("i", file_handle.read(4))[0]


def _read_uint64(file_handle):
    return struct.unpack("Q", file_handle.read(8))[0]


class RGBDFrame:
    def load(self, file_handle):
        self.camera_to_world = _read_matrix4(file_handle)
        self.timestamp_color = _read_uint64(file_handle)
        self.timestamp_depth = _read_uint64(file_handle)
        self.color_size_bytes = _read_uint64(file_handle)
        self.depth_size_bytes = _read_uint64(file_handle)
        self.color_data = file_handle.read(self.color_size_bytes)
        self.depth_data = file_handle.read(self.depth_size_bytes)

    def decompress_depth(self, compression_type, height, width):
        if compression_type == "zlib_ushort":
            depth = zlib.decompress(self.depth_data)
            return np.frombuffer(depth, dtype=np.uint16).reshape(height, width)
        if compression_type == "raw_ushort":
            return np.frombuffer(self.depth_data, dtype=np.uint16).reshape(height, width)
        raise ValueError(f"Unsupported depth compression type: {compression_type}")


class SensorData:
    def __init__(self, filename):
        self.version = None
        self.sensor_name = None
        self.intrinsic_color = None
        self.extrinsic_color = None
        self.intrinsic_depth = None
        self.extrinsic_depth = None
        self.color_compression_type = None
        self.depth_compression_type = None
        self.color_width = None
        self.color_height = None
        self.depth_width = None
        self.depth_height = None
        self.depth_shift = None
        self.frames = []
        self.load(filename)

    def load(self, filename):
        with open(filename, "rb") as file_handle:
            self.version = _read_uint64(file_handle)
            assert self.version == 4
            sensor_name_len = _read_uint64(file_handle)
            self.sensor_name = file_handle.read(sensor_name_len).decode("utf-8")
            self.intrinsic_color = _read_matrix4(file_handle)
            self.extrinsic_color = _read_matrix4(file_handle)
            self.intrinsic_depth = _read_matrix4(file_handle)
            self.extrinsic_depth = _read_matrix4(file_handle)
            self.color_compression_type = COMPRESSION_TYPE_COLOR[_read_int(file_handle)]
            self.depth_compression_type = COMPRESSION_TYPE_DEPTH[_read_int(file_handle)]
            self.color_width = _read_uint64(file_handle)
            self.color_height = _read_uint64(file_handle)
            self.depth_width = _read_uint64(file_handle)
            self.depth_height = _read_uint64(file_handle)
            self.depth_shift = struct.unpack("f", file_handle.read(4))[0]
            num_frames = _read_uint64(file_handle)
            self.frames = []
            for _ in range(num_frames):
                frame = RGBDFrame()
                frame.load(file_handle)
                self.frames.append(frame)

    def export_depth_images(self, output_path):
        os.makedirs(output_path, exist_ok=True)
        for frame_idx, frame in enumerate(self.frames):
            depth = frame.decompress_depth(
                self.depth_compression_type,
                int(self.depth_height),
                int(self.depth_width),
            )
            imageio.imwrite(os.path.join(output_path, f"{frame_idx}.png"), depth)

    def export_color_images(self, output_path):
        os.makedirs(output_path, exist_ok=True)
        if self.color_compression_type not in {"jpeg", "png"}:
            raise ValueError(f"Unsupported color compression type: {self.color_compression_type}")
        extension = "jpg" if self.color_compression_type == "jpeg" else "png"
        for frame_idx, frame in enumerate(self.frames):
            with open(os.path.join(output_path, f"{frame_idx}.{extension}"), "wb") as image_file:
                image_file.write(frame.color_data)

    def export_poses(self, output_path):
        os.makedirs(output_path, exist_ok=True)
        for frame_idx, frame in enumerate(self.frames):
            np.savetxt(os.path.join(output_path, f"{frame_idx}.txt"), frame.camera_to_world)

    def export_intrinsics(self, output_path):
        os.makedirs(output_path, exist_ok=True)
        np.savetxt(os.path.join(output_path, "intrinsic_color.txt"), self.intrinsic_color)
        np.savetxt(os.path.join(output_path, "extrinsic_color.txt"), self.extrinsic_color)
        np.savetxt(os.path.join(output_path, "intrinsic_depth.txt"), self.intrinsic_depth)
        np.savetxt(os.path.join(output_path, "extrinsic_depth.txt"), self.extrinsic_depth)
