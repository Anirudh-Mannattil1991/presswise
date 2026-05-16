"""
PRESSWISE — Textile Sensor Firmware Driver (Prototype Scaffold)
================================================================
Placeholder for STM32L4 microcontroller firmware interface.
In production, this communicates with the textile sensor MCU
via UART/BLE and parses the proprietary sensor data protocol.

Target MCU: STM32L4R5ZI (ARM Cortex-M4, 120 MHz)
Interface: UART 921600 baud / BLE 5.0

TODO:
    - Implement UART framing protocol parser
    - Add ADC calibration routines
    - Add BLE GATT service for wireless streaming
    - Add CRC error checking for frame validation
    - Implement sensor self-test sequence
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

# Frame format constants
FRAME_HEADER = b'\xAA\x55'
FRAME_FOOTER = b'\x55\xAA'
SENSOR_ROWS = 32
SENSOR_COLS = 32
FRAME_SIZE = SENSOR_ROWS * SENSOR_COLS * 2 + 8  # 2 bytes/sensor + 8 header/footer bytes


@dataclass
class SensorFrame:
    """Parsed sensor data frame from textile MCU."""
    timestamp: float
    frame_id: int
    sensor_data: np.ndarray     # (32, 32) float32, values in [0, 100]
    temperature_c: float
    battery_pct: float
    crc_valid: bool
    missing_sensors: int         # count of dead/missing sensor nodes


class TextileSensorDriver:
    """
    Interface driver for the PRESSWISE smart textile sensor array.
    Handles serial communication, frame parsing, and calibration.

    Usage:
        driver = TextileSensorDriver(port="/dev/ttyUSB0", baud=921600)
        driver.connect()
        while True:
            frame = driver.read_frame()
            if frame and frame.crc_valid:
                process(frame.sensor_data)
    """

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baud: int = 921600,
        timeout: float = 1.0,
    ) -> None:
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self._serial = None
        self._frame_count = 0
        self._calibration_offset: Optional[np.ndarray] = None

    def connect(self) -> bool:
        """Open serial connection to sensor MCU."""
        try:
            import serial  # pyserial
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baud,
                timeout=self.timeout,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
            )
            # TODO: Send handshake command and verify MCU response
            return True
        except Exception as e:
            print(f"[TextileSensorDriver] Connection failed: {e}")
            return False

    def disconnect(self) -> None:
        if self._serial and self._serial.is_open:
            self._serial.close()

    def read_frame(self) -> Optional[SensorFrame]:
        """
        Read and parse one sensor frame from serial port.

        Returns:
            SensorFrame if successfully parsed, None otherwise.

        TODO: Implement actual frame parsing per MCU protocol spec.
        """
        # TODO: Read FRAME_SIZE bytes from serial
        # TODO: Validate header/footer
        # TODO: Parse ADC values (12-bit, 0–4095) → pressure units
        # TODO: Apply calibration offset
        # TODO: Validate CRC-16/CCITT
        raise NotImplementedError(
            "TextileSensorDriver.read_frame() not yet implemented. "
            "Use SimulatedSensorDriver for development."
        )

    def calibrate(self, n_frames: int = 30) -> None:
        """
        Collect baseline frames with no patient (empty mattress)
        and compute per-sensor offset calibration matrix.

        TODO: Implement calibration sequence.
        """
        raise NotImplementedError("Calibration not yet implemented")

    @staticmethod
    def _parse_adc_to_pressure(adc_value: int) -> float:
        """
        Convert raw 12-bit ADC reading to pressure units [0, 100].

        TODO: Use actual calibration curve from sensor characterisation.
        Provisional linear mapping:
            0 ADC → 0 pressure units
            4095 ADC → 100 pressure units
        """
        return float(np.clip(adc_value / 4095.0 * 100.0, 0, 100))

    @staticmethod
    def _compute_crc16(data: bytes) -> int:
        """CRC-16/CCITT checksum for frame validation."""
        crc = 0xFFFF
        for byte in data:
            crc ^= byte << 8
            for _ in range(8):
                if crc & 0x8000:
                    crc = (crc << 1) ^ 0x1021
                else:
                    crc <<= 1
            crc &= 0xFFFF
        return crc


class SimulatedSensorDriver:
    """
    Simulated sensor driver for development and testing.
    Generates realistic synthetic pressure frames without hardware.
    """

    def __init__(self, patient_weight_kg: float = 70.0, posture: str = "supine") -> None:
        self.patient_weight_kg = patient_weight_kg
        self.posture = posture
        self._frame_count = 0
        self._start_time = time.time()
        self._rng = np.random.default_rng(42)

    def read_frame(self) -> SensorFrame:
        """Generate a synthetic sensor frame."""
        # Import generator from ML pipeline
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml"))
        from data.synthetic_generator import generate_dense_map, dense_to_sparse

        elapsed = time.time() - self._start_time
        drift = min(elapsed / 3600.0, 1.0) * 8.0

        dense = generate_dense_map(
            posture=self.posture,
            weight_kg=self.patient_weight_kg,
            rng=self._rng,
            drift=drift,
        )
        sparse = dense_to_sparse(dense, rng=self._rng)
        missing = int((sparse == 0).sum())

        self._frame_count += 1
        return SensorFrame(
            timestamp=time.time(),
            frame_id=self._frame_count,
            sensor_data=sparse,
            temperature_c=37.0 + self._rng.normal(0, 0.5),
            battery_pct=max(0, 100 - self._frame_count * 0.01),
            crc_valid=True,
            missing_sensors=missing,
        )
