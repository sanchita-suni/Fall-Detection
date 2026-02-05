import asyncio
import csv
from datetime import datetime
from bleak import BleakClient, BleakScanner

# Must match the UUID in your Arduino code
CHARACTERISTIC_UUID = "19B10001-E8F2-537E-4F6C-D104768A1214"
FILE_NAME = "baseline_data.csv"

def notification_handler(sender, data):
    decoded_data = data.decode('utf-8')
    
    # Split the string "ax,ay,az,gx,gy,gz" into a list
    values = decoded_data.split(',')
    
    # Add a timestamp so you can track the duration of your "Walk" vs "Idle"
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    row = [timestamp] + values

    with open(FILE_NAME, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row)
    
    print(f"Logged: {row}")

async def main():
    # Create the CSV and add headers if it's a new file
    with open(FILE_NAME, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Accel_X", "Accel_Y", "Accel_Z", "Gyro_X", "Gyro_Y", "Gyro_Z"])

    print("Searching for Nano-IMU-Logger...")
    device = await BleakScanner.find_device_by_name("Nano-IMU-Logger")
    
    if not device:
        print("Device not found. Check battery and Bluetooth settings.")
        return

    async with BleakClient(device) as client:
        print(f"Connected! Recording to {FILE_NAME}...")
        await client.start_notify(CHARACTERISTIC_UUID, notification_handler)
        
        # Set this to 600 for your full 10-minute session
        await asyncio.sleep(600) 
        
        await client.stop_notify(CHARACTERISTIC_UUID)
        print("Data collection complete.")

if __name__ == "__main__":
    asyncio.run(main())