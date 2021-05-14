import numpy as np
import random


class ZoneGenerator:

    def __init__(self, num_zones, employed_car_bounds=(0, 1000), employed_no_car_bounds=(0, 600),
                 workplace_bounds=(0, 2000), shopping_bounds=(0, 10000), others_bounds=(0, 3000),
                 workplace_total_std=100):

        # Vars
        self.employed_car_bounds = employed_car_bounds
        self.employed_no_car_bounds = employed_no_car_bounds
        self.workplace_bounds = workplace_bounds
        self.shopping_bounds = shopping_bounds
        self.others_bounds = others_bounds
        self.num_zones = num_zones

        # create overall development first, then dissect to individual level
        self.total_workplaces = round(num_zones * random.gauss((self.workplace_bounds[1] - self.workplace_bounds[0]) /
                                                               2.0, workplace_total_std))

        self.total_shopping = random.randint(self.shopping_bounds[0], self.shopping_bounds[1]) * num_zones
        self.total_others = random.randint(self.others_bounds[0], self.others_bounds[1]) * num_zones
        self.total_employees = self.total_workplaces + (
                    (self.total_shopping + self.total_others) / num_zones) * random.uniform(0, 0.3)

    def create_zone(self, Visum, zone_id, x_coord, y_coord, connected_node):

        # Create Zone in Visum
        new_zone = Visum.Net.AddZone(zone_id)
        new_zone.SetAttValue("NAME", "zone " + str(zone_id))
        new_zone.SetAttValue("XCOORD", str(x_coord))
        new_zone.SetAttValue("YCOORD", str(y_coord))
        Visum.Net.AddConnector(new_zone, connected_node)

        # Create attributes
        # First create workplaces and where people live (inversely proportional)

        workplaces_upperboard = int(round(max(0, min(self.total_employees, self.workplace_bounds[1]))))
        workplaces = random.randint(self.workplace_bounds[0], workplaces_upperboard)
        self.total_workplaces -= workplaces

        employed_total_upperbound = max(0, min(max(self.workplace_bounds[1] - workplaces, 0), self.total_employees))
        employed_total = random.randint(self.employed_car_bounds[0] + self.employed_no_car_bounds[0],
                                        employed_total_upperbound)
        self.total_employees -= employed_total
        employed_car = random.randint(self.employed_car_bounds[0], min(employed_total, self.employed_car_bounds[1]))
        employed_no_car = random.randint(self.employed_no_car_bounds[0], min(employed_total - employed_car,
                                                                             self.employed_no_car_bounds[1]))

        # TODO: check if this system makes sense

        # Do with no interdependence uniform generation of shopping and other
        shopping_bound = max(0, min(self.total_shopping, self.shopping_bounds[1]))
        shopping = random.randint(self.shopping_bounds[0], shopping_bound)
        self.total_shopping -= shopping

        others_bound = max(0, min(self.total_others, self.others_bounds[1]))
        others = random.randint(self.others_bounds[0], others_bound)
        self.total_others -= others

        #  assign
        new_zone.SetAttValue("EC", str(employed_car))
        new_zone.SetAttValue("ENC", str(employed_no_car))
        new_zone.SetAttValue("WP", str(workplaces))
        new_zone.SetAttValue("SHOPPING", str(shopping))
        new_zone.SetAttValue("OTHERS", str(others))

        return new_zone

    def get_zone_prio(self, zone):

        total = 0

        # calculate prio
        total += float(zone.AttValue("EC"))
        total += float(zone.AttValue("ENC"))
        total += float(zone.AttValue("WP"))
        total += float(zone.AttValue("SHOPPING"))
        total += float(zone.AttValue("SHOPPING"))

        return total