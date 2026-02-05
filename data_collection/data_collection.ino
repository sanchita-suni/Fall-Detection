#include <ArduinoBLE.h>
#include <Arduino_LSM9DS1.h>

BLEService imuService("19B10000-E8F2-537E-4F6C-D104768A1214"); 
// Increased buffer to 40 to fit Accel + Gyro strings
BLEStringCharacteristic imuData("19B10001-E8F2-537E-4F6C-D104768A1214", BLENotify, 40);

void setup() {
  if (!IMU.begin() || !BLE.begin()) {
    while (1); 
  }

  BLE.setLocalName("Nano-IMU-Logger");
  BLE.setAdvertisedService(imuService);
  imuService.addCharacteristic(imuData);
  BLE.addService(imuService);
  BLE.advertise();
}

void loop() {
  BLEDevice central = BLE.central();
  if (central && central.connected()) {
    while (central.connected()) {
      float ax, ay, az, gx, gy, gz;
      if (IMU.accelerationAvailable() && IMU.gyroscopeAvailable()) {
        IMU.readAcceleration(ax, ay, az);
        IMU.readGyroscope(gx, gy, gz);
        
        // Format: ax,ay,az,gx,gy,gz
        String dataString = String(ax) + "," + String(ay) + "," + String(az) + "," + 
                            String(gx) + "," + String(gy) + "," + String(gz);
        
        imuData.writeValue(dataString);
        delay(50); // 20Hz sampling rate
      }
    }
  }
}