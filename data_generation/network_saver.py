import json


class NetworkSaver:

    def save(self, headway_secs, path_to_save_json, Visum, generator=None, verbose=False):

        network_dic = {}

        # TODO: Save VISUM hyperparameters

        # add in all nodes
        network_dic["nodes"] = {}
        node_values = list(Visum.Net.Nodes.GetMultipleAttributes(['NO', 'XCOORD', 'YCOORD', 'NUMLINKS']))

        if verbose:
            print("Number of nodes actually generated: " + str(len(node_values)))
            if generator is not None:
                print("Number of nodes aimed: " + str(generator.nr_nodes))

        for node_id, node_xcoord, node_ycoord, node_numlinks in node_values:
            network_dic["nodes"][int(node_id)] = {}
            network_dic["nodes"][int(node_id)]["x_coord"] = node_xcoord
            network_dic["nodes"][int(node_id)]["y_coord"] = node_ycoord
            network_dic["nodes"][int(node_id)]["num_links"] = node_numlinks
            network_dic["nodes"][int(node_id)]["pax_board"] = {}
            network_dic["nodes"][int(node_id)]["pax_alight"] = {}

        # save zones
        network_dic["zones"] = {}
        zone_values = list(Visum.Net.Zones.GetMultipleAttributes(['NO', 'EC', 'ENC', 'WP', 'SHOPPING', 'OTHERS']))
        for zone_id, employed_car, employed_no_car, workplaces, shopping, others in zone_values:
            network_dic["zones"][int(zone_id)] = {}
            network_dic["zones"][int(zone_id)]["connected_nodes"] = []
            network_dic["zones"][int(zone_id)]["employed_car"] = employed_car
            network_dic["zones"][int(zone_id)]["employed_no_car"] = employed_no_car
            network_dic["zones"][int(zone_id)]["workplaces"] = workplaces
            network_dic["zones"][int(zone_id)]["shopping"] = shopping
            network_dic["zones"][int(zone_id)]["others"] = others

        # save connectors
        connector_values = list(Visum.Net.Connectors.GetMultipleAttributes(['ZONENO', 'NODENO']))
        for zone_id, node_id in connector_values:
            if int(node_id) not in network_dic["zones"][int(zone_id)]["connected_nodes"]:
                network_dic["zones"][int(zone_id)]["connected_nodes"].append(int(node_id))

        # save stops
        stop_values = list(Visum.Net.StopPoints.GetMultipleAttributes(
            ['NO', 'NODENO', 'NUMLINES', 'PASSBOARD(AP)', 'PASSALIGHT(AP)', 'PASSORIGIN(AP)', 'PASSDESTINATION(AP)',
             'PASSTRANSTOTAL(AP)']))
        network_dic["stops"] = {}
        for stop_id, node_id, num_lines, pass_board, pass_alight, pass_origin, pass_destination, pass_trans_total in stop_values:
            network_dic["stops"][int(stop_id)] = {}
            network_dic["stops"][int(stop_id)]["node"] = int(node_id)
            network_dic["stops"][int(stop_id)]["num_lines"] = num_lines
            network_dic["stops"][int(stop_id)]["pax_boarding"] = pass_board
            network_dic["stops"][int(stop_id)]["pax_alighting"] = pass_alight
            network_dic["stops"][int(stop_id)]["pax_origin"] = pass_origin
            network_dic["stops"][int(stop_id)]["pax_destination"] = pass_destination
            network_dic["stops"][int(stop_id)]["pax_trans_total"] = pass_trans_total

        # Save links
        link_values = list(Visum.Net.Links.GetMultipleAttributes(
            ['NO', 'FROMNODENO', 'TONODENO', 'TYPENO', 'LENGTH', 'NUMLANES', 'CAPPRT', 'V0PRT', 'VOLVEHPRT(AP)',
             'VOLPERSPUT(AP)',
             'VOLPERSWITHOUTWALKPUT(AP)', 'VCUR_PRTSYS(C)', 'T0_PRTSYS(C)', 'TCUR_PRTSYS(C)', 'T_PUTSYS(B)',
             'T_PUTSYS(W)', 'ISFORWARD']))
        network_dic["links"] = {}
        for link_id, origin_node_id, destination_node_id, link_type, link_length, link_numlanes, link_prt_capacity, link_prt_v0, link_prt_volume, link_put_volume, link_put_volume_without_walk, link_prt_vcur, link_prt_t0, like_prt_tcur, link_put_tcur_bus, link_put_tcur_walk, isforward in link_values:

            forward = "forward" if isforward > 0.7 else "backward"  # Forward is measured as a float (0 = False, 1 = True)

            if int(link_id) not in network_dic["links"].keys():
                network_dic["links"][int(link_id)] = {}

            network_dic["links"][int(link_id)][str(forward)] = {}

            network_dic["links"][int(link_id)][str(forward)]["bus_line"] = False
            network_dic["links"][int(link_id)][str(forward)]["headway"] = 0

            network_dic["links"][int(link_id)][str(forward)]["origin_node_id"] = origin_node_id
            network_dic["links"][int(link_id)][str(forward)]["destination_node_id"] = destination_node_id
            network_dic["links"][int(link_id)][str(forward)]["link_type"] = link_type
            network_dic["links"][int(link_id)][str(forward)]["link_length"] = link_length
            network_dic["links"][int(link_id)][str(forward)]["link_numlanes"] = link_numlanes
            network_dic["links"][int(link_id)][str(forward)]["link_prt_capacity"] = link_prt_capacity
            network_dic["links"][int(link_id)][str(forward)]["link_prt_v0"] = link_prt_v0
            network_dic["links"][int(link_id)][str(forward)]["link_prt_volume"] = link_prt_volume
            network_dic["links"][int(link_id)][str(forward)]["link_put_volume"] = link_put_volume
            network_dic["links"][int(link_id)][str(forward)][
                "link_put_volume_without_walk"] = link_put_volume_without_walk
            network_dic["links"][int(link_id)][str(forward)]["link_prt_vcur"] = link_prt_vcur
            network_dic["links"][int(link_id)][str(forward)]["link_prt_t0"] = link_prt_t0
            network_dic["links"][int(link_id)][str(forward)]["like_prt_tcur"] = like_prt_tcur
            network_dic["links"][int(link_id)][str(forward)]["link_put_tcur_bus"] = link_put_tcur_bus
            network_dic["links"][int(link_id)][str(forward)]["link_put_tcur_walk"] = link_put_tcur_walk

        # Save bus lines
        lines_all = list(Visum.Net.LineRoutes.GetAll)
        network_dic["bus_lines"] = {}
        for lineroute in lines_all:

            line_id = lineroute.AttValue("NAME")
            linerouteitems = list(lineroute.LineRouteItems.GetAll)

            network_dic["bus_lines"][line_id] = {}
            network_dic["bus_lines"][line_id]["p_trips_unlinked"] = lineroute.AttValue("PTRIPSUNLINKED(AP)")
            network_dic["bus_lines"][line_id]["link_run_time"] = lineroute.AttValue("LINKRUNTIME")
            network_dic["bus_lines"][line_id]["length"] = lineroute.AttValue("LENGTH")
            network_dic["bus_lines"][line_id]["nodes"] = []
            network_dic["bus_lines"][line_id]["links"] = []

            for route_item in linerouteitems:
                outlink_id = route_item.AttValue("OUTLINK\\NO")
                inlink_id = route_item.AttValue("OUTLINK\\NO")
                node_id = route_item.AttValue("NODENO")

                # First add to existing link data
                for dir in ["forward", "backward"]:
                    if outlink_id is not None:
                        network_dic["links"][int(outlink_id)][dir]["bus_line"] = True
                        network_dic["links"][int(outlink_id)][dir]["headway"] = headway_secs

                    if inlink_id is not None:
                        network_dic["links"][int(inlink_id)][dir]["headway"] = headway_secs
                        network_dic["links"][int(inlink_id)][dir]["bus_line"] = True

                # Add extra part for buslines

                # Links
                if outlink_id is not None:
                    network_dic["bus_lines"][line_id]["links"].append(int(outlink_id))

                # Nodes
                network_dic["bus_lines"][line_id]["nodes"].append(node_id)
                network_dic["nodes"][node_id]["pax_board"][line_id] = route_item.AttValue("PASSBOARD(AP)")
                network_dic["nodes"][node_id]["pax_alight"][line_id] = route_item.AttValue("PASSALIGHT(AP)")

        # Save file
        # path_to_save_json = "D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\synthetic_10k\\generated_json\\" + str(current_run_index) + "_" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + ".json"
        with open(path_to_save_json, 'w') as outfile:
            json.dump(network_dic, outfile, indent=4)
