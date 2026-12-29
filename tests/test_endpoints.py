import requests
import time

API_BASE = "http://localhost:5000"


def send_request(endpoint, method="POST", data=None):
    try:
        print(f"\n>> Sending {method} request to /{endpoint}...")
        if method == "POST":
            resp = requests.post(f"{API_BASE}/{endpoint}", json=data)
        else:
            resp = requests.get(f"{API_BASE}/{endpoint}")

        print(f"<< Response [{resp.status_code}]: {resp.json()}")
        return resp.json()
    except requests.exceptions.ConnectionError:
        print(f"\nError: Could not connect to {API_BASE}. Is Flask running?")
        return None
    except Exception as e:
        print(f"\nError: {e}")
        return None


def print_menu():
    print("\n" + "="*40)
    print("   Fin-Ally API TESTER MENU")
    print("="*40)
    print("--- Lifecycle ---")
    print(" 1: /connect            (Wake up UI)")
    print(" 2: /status             (Get current state)")
    print(" 3: /finish             (Disconnect / Reset)")
    print("\n--- Standard Counting ---")
    print(" 4: /start_count        (Start normal counting)")
    print(" 5: /stop_counting      (Stop and return final count)")
    print("\n--- Sampling Flow ---")
    print(" 6: /start_sampling     (Start live counting & length tracking)")
    print(" 7: /stop_sampling      (Stop and return count + average_length)")
    print("\n--- System Control ---")
    print(" 8: /restart            (Restart Fin-Ally service)")
    print(" 9: /reboot             (Terminate & reboot Pi)")
    print("10: /shutdown           (Terminate & power off Pi)")
    print("\n 0: Exit script")
    print("="*40)


if __name__ == "__main__":
    print("Initializing NETGAINS API Tester...")

    while True:
        print_menu()
        choice = input("Enter a number to trigger an endpoint: ").strip()

        if choice == '1':
            send_request("connect")
        elif choice == '2':
            send_request("status", method="GET")
        elif choice == '3':
            send_request("finish")

        elif choice == '4':
            send_request("start_count")
        elif choice == '5':
            send_request("stop_counting")

        elif choice == '6':
            send_request("start_sampling")
        elif choice == '7':
            send_request("stop_sampling")

        elif choice == '8':
            send_request("restart")
            print("Waiting 5 seconds for systemd to restart the service...")
            time.sleep(5)
        elif choice == '9':
            send_request("reboot")
            print("Reboot triggered. Exiting tester...")
            break
        elif choice == '10':
            send_request("shutdown")
            print("Shutdown triggered. Exiting tester...")
            break

        elif choice == '0':
            print("Exiting tester...")
            break
        else:
            print("Invalid choice, please try again.")

        time.sleep(0.5) 