import numpy as np
import random


class ZoneGenerator:

    def __init__(self, num_zones, seed, employed_no_car_proportion_mean=0.25, employed_no_car_proportion_std=0.1,
                 workplace_and_employee_bounds=(0, 1500), shopping_bounds=(0, 2000), others_bounds=(0, 2000),
                 workplace_total_per_zone_std=100, work_total_per_zone_mean=1000):
        # Approach:
        # Total workplaces = total employees (=residents)
        # Create distribution of workplaces inverse to total employees for each zone

        random.seed(seed)

        # Vars
        self.workplace_and_employee_bounds = workplace_and_employee_bounds
        self.shopping_bounds = shopping_bounds
        self.others_bounds = others_bounds
        self.num_zones = num_zones

        # create overall development first, then dissect to individual level
        self.total_workplaces = round(num_zones * random.gauss(work_total_per_zone_mean, workplace_total_per_zone_std))

        self.total_shopping = random.randint(self.shopping_bounds[0], self.shopping_bounds[1]) * num_zones
        self.total_others = random.randint(self.others_bounds[0], self.others_bounds[1]) * num_zones
        self.total_employees = self.total_workplaces

        # Distribution assignment
        # make binary distinction between work/home zones
        self.work_zones = [0, 1] * round(self.num_zones * 0.6)
        self.work_zones = random.sample(self.work_zones, self.num_zones)

        self.workplace_distribution = [random.uniform(self.workplace_and_employee_bounds[0],
                                                      self.workplace_and_employee_bounds[1]) for x in
                                       range(self.num_zones)]
        self.workplace_distribution = [self.workplace_distribution[idx] * self.work_zones[idx] for idx in
                                       range(self.num_zones)]
        self.workplace_distribution = [x * (1.0/sum(self.workplace_distribution)) * self.total_workplaces for x in
                                       self.workplace_distribution]

        self.employee_distribution = [random.uniform(0, max(self.workplace_and_employee_bounds[1] - x, 0)) for x in
                                      self.workplace_distribution]
        self.employee_distribution = [x * (1.0 / sum(self.employee_distribution)) * self.total_employees for x in
                                      self.employee_distribution]

        self.employee_distribution_no_car_ratio = [random.gauss(employed_no_car_proportion_mean,
                                                                employed_no_car_proportion_std)
                                                   for x in range(self.num_zones)]
        self.employee_distribution_no_car = [self.employee_distribution[x] * self.employee_distribution_no_car_ratio[x]
                                             for x in range(self.num_zones)]
        self.employee_distribution_car = [self.employee_distribution[x] * (1-self.employee_distribution_no_car_ratio[x])
                                          for x in range(self.num_zones)]
        self.internal_zone_id = 0

    def create_zone(self, Visum, zone_id, x_coord, y_coord, connected_node):

        # TODO: improve algorithm by creating distribution at the start and then just using that

        # Create Zone in Visum
        new_zone = Visum.Net.AddZone(zone_id)
        new_zone.SetAttValue("NAME", "zone " + str(zone_id))
        new_zone.SetAttValue("XCOORD", str(x_coord))
        new_zone.SetAttValue("YCOORD", str(y_coord))
        Visum.Net.AddConnector(new_zone, connected_node)

        # Create attributes
        employed_car = max(self.employee_distribution_car[self.internal_zone_id], 0)
        employed_no_car = max(self.employee_distribution_no_car[self.internal_zone_id], 0)
        workplaces = max(self.workplace_distribution[self.internal_zone_id], 0)

        # TODO: check if this system makes sense

        # Do with no interdependence uniform generation of shopping and other
        shopping_bound = max(0, min(self.total_shopping, self.shopping_bounds[1]))
        shopping = max(random.randint(self.shopping_bounds[0], shopping_bound), 0)
        self.total_shopping -= shopping

        others_bound = max(0, min(self.total_others, self.others_bounds[1]))
        others = max(random.randint(self.others_bounds[0], others_bound), 0)
        self.total_others -= others

        #  assign
        new_zone.SetAttValue("EC", str(employed_car))
        new_zone.SetAttValue("ENC", str(employed_no_car))
        new_zone.SetAttValue("WP", str(workplaces))
        new_zone.SetAttValue("SHOPPING", str(shopping))
        new_zone.SetAttValue("OTHERS", str(others))

        # Internal
        self.internal_zone_id += 1

        return new_zone

    def get_zone_prio(self, zone):

        total = 0

        # calculate prio
        total += float(zone.AttValue("EC"))
        total += float(zone.AttValue("ENC"))
        total += float(zone.AttValue("WP"))
        # total += float(zone.AttValue("SHOPPING"))
        # total += float(zone.AttValue("OTHERS"))

        return total