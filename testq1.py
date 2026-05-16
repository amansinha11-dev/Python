class IPLClub:
    total_amount = 0                    

    def __init__(self, serial_number, Name_of_the_player, amount_paid):
        self.serial_number     = serial_number
        self.Name_of_the_player = Name_of_the_player
        self.amount_paid       = amount_paid
        IPLClub.total_amount   += amount_paid

    def Display(self):
        print("Serial No   :", self.serial_number)
        print("Player Name :", self.Name_of_the_player)
        print("Amount Paid :", self.amount_paid, "crore")
        print("")

p1 = IPLClub(1, "Virat Kohli",  15)
p2 = IPLClub(2, "Rohit Sharma", 12)
p3 = IPLClub(3, "MS Dhoni",     14)

p1.Display()
p2.Display()
p3.Display()

print("Total Amount Spent by Club:", IPLClub.total_amount, "crore")
