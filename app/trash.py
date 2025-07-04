# @app.post("/robot_ztnz_test")
# async def robot_ztnz_test(modelForTest: ModelForTest):
#     dir = "./tmp" + "/wz0101003-01"
#     if not os.path.exists(dir):
#         os.makedirs(dir)
#     else:
#         shutil.rmtree(dir)
#         os.makedirs(dir)
#     cheat_list = get_now_shelf_books_tmp("wz0101003", 1)
#     for barcode in cheat_list:
#         shutil.copy("E:\\precapture\\res-imgs\\" + barcode + ".jpg", dir)
#     tmp_PictureSimilarity_arg_dict = {
#         'model_path': 'PictureSimilarity/weights/best_epoch_weights-small-ignore-is-similar-datasets-9-2.pt',
#         'img_h': 128,
#         'img_w': 384,
#         'feature_device': 'cuda',
#         'vector_dim': 1024,
#         'index_type': 'Flat',
#         'data_dir': dir,
#         'rebuild_index_db': True,
#         'save_index_db_path': 'PictureSimilarity/tmp_image_vector.index',
#         'img_name_list_path': 'PictureSimilarity/tmp_img_name_list.json'}
#     tmp_PictureSimilarity_model = Img_search(**tmp_PictureSimilarity_arg_dict)
#     loop = asyncio.get_event_loop()
#     result_barcode_list = []
#     img_array = np.fromstring(base64.b64decode(modelForTest.picture), np.uint8)
#     picture = cv2.imdecode(img_array, cv2.COLOR_RGB2BGR)
#     # pure_shelf_picture = shelf_loc(picture)
#     book_image_list = book_spine(picture)
#     # processed_book_image_list = smart_resize(book_image_list)
#     for book_image in book_image_list:
#         logger.info(book_image.shape)
#         logger.info(book_image.shape[1] / book_image.shape[0])
#         if book_image.shape[1] / book_image.shape[0] < 10:
#             continue
#         print(tmp_PictureSimilarity_model.similar_search(
#             vector_query=np.array(
#                 [PictureSimilarity_model.feature_extractor(
#                     Image.fromarray(cv2.cvtColor(book_image, cv2.COLOR_BGR2RGB)))]),
#             top_k=2
#         )
#         )
#         # book_image = smart_resize_single(book_image)
#         # result_barcode_list.append(await loop.run_in_executor(executor, book_to_barcode, book_image))
#     return result_barcode_list
#     # return {"code": 200, "data": "success"}
#
#
#
#
# @app.post("/robot_ztnz")
# async def robot_ztnz(paramsFromRobot: ParamsFromRobot):
#     loop = asyncio.get_event_loop()
#     picture_dict = {}
#     for pictureVO in paramsFromRobot.PictureVOs:
#         picture_dict[pictureVO.layerorder] = cv2.imdecode(np.fromstring(base64.b64decode(pictureVO.data),
#                                                                         np.uint8),
#                                                           cv2.COLOR_RGB2BGR)
#     loop.run_in_executor(executor, shelf_to_barcode_test, picture_dict, paramsFromRobot.shelfCode,
#                          paramsFromRobot.layer)
#     return {"code": 200, "data": "success"}
#
#
# def shelf_to_barcode(pic_dict, shelfCode, layer):
#     cheat_list = get_now_shelf_books_tmp(shelfCode, layer)
#     last_rankNo = 0
#     book_image_list = []
#     for layerorder in range(1, len(pic_dict) + 1):
#         layer_book_image_list = []
#         shelf_image = pic_dict[layerorder]
#         spines = book_spine(shelf_image)
#         for spine in spines:
#             sp_text = spine_text(spine)
#             spine_dict = {
#                 "rankNo": last_rankNo,
#                 "spine_pic": spine,
#                 "spine_text": sp_text
#             }
#             last_rankNo += 1
#             layer_book_image_list.append(spine_dict)
#         book_image_list.append(layer_book_image_list)
#     first_two = book_image_list[:2]
#     step_one = deduplication(first_two[0], first_two[1])
#     step_two = deduplication(step_one, book_image_list[2])
#     res = requests.post("http://10.0.0.120:8080/feature/getByBarcodes", json=cheat_list)
#     trusted_map = {}
#     step_two_text_list = []
#     for step_two_item in step_two:
#         step_two_text_list.append(step_two_item["spine_text"])
#     logger.info(step_two_text_list)
#     cheat_list_text_list = []
#     for item in res.json()["data"]:
#         cheat_list_text_list.append(item["ocrtext"])
#     logger.info(cheat_list_text_list)
#
#
# def shelf_to_barcode_test(pic_dict, shelfCode, layer):
#     # cheat list
#
#     cheat_list = get_now_shelf_books(shelfCode, layer)
#
#     result_barcode_list = []
#     book_image_list = []
#     for layerorder in range(1, len(pic_dict) + 1):
#         layer_book_image_list = []
#         shelf_image = pic_dict[layerorder]
#         layer_book_image_list.extend(book_spine(shelf_image))
#         book_image_list.append(layer_book_image_list)
#
#     sp_text_list = []
#     for layer_book_image_list_1 in book_image_list:
#         layer_sp_text_list = []
#         for index, book_image in enumerate(layer_book_image_list_1):
#             if book_image.shape[1] / book_image.shape[0] < 10 or book_image.shape[1] < 1000:
#                 continue
#             book_image = smart_resize_single(book_image)
#             ocr_result = spine_text(book_image).encode("utf-8", errors='ignore').decode("utf-8")
#             if len(ocr_result) >= 2:
#                 layer_sp_text_list.append(ocr_result)
#             cv2.imwrite("./image/" + str(time.time()) + ".jpg", book_image)
#         sp_text_list.append(layer_sp_text_list)
#     first_two = sp_text_list[:2]
#     step_one = deduplication_test(first_two[0], first_two[1])
#     step_two = deduplication_test(step_one, sp_text_list[2])
#     res = requests.post("http://10.0.0.120:8080/feature/getByBarcodes", json=cheat_list)
#     trusted_map = {}
#     logger.info(step_two)
#     cheat_ocrtext = []
#     for item in res.json()["data"]:
#
#         scores = TextSimilarity_model.similarity(item["ocrtext"], step_two)
#         cheat_ocrtext.append(item["ocrtext"])
#         rankNo = scores.argmax().item()
#         # logger.info(scores.argmax() + " " + item["ocrtext"])
#         if rankNo in trusted_map:
#             # TODO
#             logger.info("repeat" + str(rankNo) + item["ocrtext"] + item["barcode"])
#             rankNo = scores.topk(2)[1][0][1].item()
#         trusted_map[rankNo] = item["barcode"]
#         # logger.info("rankNo:" + str(rankNo) + step_two[rankNo])
#     logger.info(cheat_ocrtext)
#     logger.info("trusted_map:" + trusted_map.__str__())
#     sorted_key = sorted(trusted_map.keys(), key=lambda x: int(x))
#     for key in sorted_key:
#         logger.info(trusted_map[key])
#         result_barcode_list.append(trusted_map[key])
#     logger.info(result_barcode_list)
#     ResultVOList = []
#     ResultVO = {
#         "layer": layer,
#         "shelfCode": shelfCode,
#         "bookUids": result_barcode_list
#     }
#     ResultVOList.append(ResultVO)
#     uploadResult = requests.post("http://10.0.0.120:8895/rfid/job/upByRobot", json=ResultVOList)
#     logger.info(uploadResult.text)
#     # for book_image in book_image_list:
#     #     if book_image.shape[1] / book_image.shape[0] < 10:
#     #         continue
#     #     book_image = smart_resize_single(book_image)
#     #     barcode = book_to_barcode(book_image)
#     #     if barcode not in result_barcode_list:
#     #         result_barcode_list.append(barcode)
#     # trustable_barcode_list = []
#     # for result_barcode in result_barcode_list:
#     #     if result_barcode in cheat_list:
#     #         print(result_barcode)
#     #         trustable_barcode_list.append(result_barcode)
#     # logger.info(result_barcode_list)
#     # logger.info(trustable_barcode_list)
#
# def deduplication(dict1, dict2):
#     text1 = []
#     text2 = []
#     for item1 in dict1:
#         text1.append(item1["spine_text"])
#     for item2 in dict2:
#         text2.append(item2["spine_text"])
#     scores = TextSimilarity_model.similarity(text2, text1)
#     scores_np = scores.numpy()
#     # print(scores_np)
#     index_to_remove_list1 = []
#     index_to_remove_list2 = []
#     now_index = 0
#     for i in range(0, len(text2)):
#         data = scores_np[i]
#         mean = np.mean(data)
#         std = np.std(data)
#         threshold = mean + 2 * std
#         outlier = data[data > threshold]
#         if outlier.size > 0:
#             target_number = outlier.max()
#             # print(type(target_number))
#             if np.where(data == target_number)[0].item() > now_index:
#                 now_index = np.where(data == target_number)[0].item()
#                 index_to_remove_list1.append(np.where(data == target_number)[0].item())
#                 index_to_remove_list2.append(i)
#             else:
#                 break
#     pair_dict = {}
#     last_list2_index = 0
#     target_list = []
#     for index, item in enumerate(index_to_remove_list1):
#         pair_dict[item] = index_to_remove_list2[index]
#
#     for list1_index, list1_item in enumerate(dict1):
#         if list1_index not in index_to_remove_list1:
#             target_list.append(list1_item)
#         else:
#             for j in range(last_list2_index, pair_dict[list1_index]):
#                 target_list.append(dict2[j])
#                 last_list2_index = pair_dict[list1_index]
#             target_list.append(list1_item)
#     for other_index in range(last_list2_index, len(dict2)):
#         target_list.append(dict2[other_index])
#     return target_list
#
#
# def deduplication_test(text1, text2):
#     if len(text1) == 0:
#         return []
#     elif len(text2) == 0:
#         return text1
#     scores = TextSimilarity_model.similarity(text2, text1)
#     scores_np = scores.numpy()
#     # print(scores_np)
#     index_to_remove_list1 = []
#     index_to_remove_list2 = []
#     now_index = 0
#     for i in range(0, len(text2)):
#         data = scores_np[i]
#         mean = np.mean(data)
#         std = np.std(data)
#         threshold = mean + 2 * std
#         outlier = data[data > threshold]
#         if outlier.size > 0:
#             target_number = outlier.max()
#             # print(type(target_number))
#             if np.where(data == target_number)[0].item() > now_index:
#                 now_index = np.where(data == target_number)[0].item()
#                 index_to_remove_list1.append(np.where(data == target_number)[0].item())
#                 index_to_remove_list2.append(i)
#             else:
#                 continue
#             # print(i, target_number, np.where(data == target_number)[0].item())
#         else:
#             print(i, )
#     pair_dict = {}
#     last_list2_index = 0
#     target_list = []
#     for index, item in enumerate(index_to_remove_list1):
#         pair_dict[item] = index_to_remove_list2[index]
#     for list1_index, list1_item in enumerate(text1):
#         if list1_index not in index_to_remove_list1:
#             target_list.append(list1_item)
#         else:
#             for j in range(last_list2_index + 1, pair_dict[list1_index]):
#                 target_list.append(text2[j])
#             last_list2_index = pair_dict[list1_index]
#             target_list.append(list1_item)
#     for other_index in range(last_list2_index + 1, len(text2)):
#         target_list.append(text2[other_index])
#     return target_list
#
#
# def get_now_shelf_books(shelfCode, layer):
#     shelf_to_shelfCodeandLayer = {
#         "wz0101001": {
#             "1": "0100010001",
#             "2": "0100010002"},
#         "wz0101002": {
#             "1": "0100020006",
#             "2": "0100020007"
#         }
#     }
#     real_shelfCodeandLayer = shelf_to_shelfCodeandLayer[shelfCode][str(layer)]
#     res = requests.get("http://192.168.13.120:8070/shelfbooks",
#                        params={"shelfcode": real_shelfCodeandLayer})
#     # print(res.json())
#     cheat_list = []
#     for item in res.json():
#         # print(item)
#         cheat_list.append(item["BookId"])
#         # print(item["BookId"])
#         # print(item["BookName"])
#         # print(item["Author"])
#     return cheat_list
#
#
# def get_now_shelf_books_tmp(shelfCode, layer):
#     # TODO: get list from sdk
#     cheatlist = {
#         "wz0201001": {
#             "2": ["30030770", "30031481", "30030790", "30030804", "30030688", "30031496", "30030967", "30030669",
#                   "30030798", "30030755",
#                   "30030661", "30030660", "30030656", "30030127", "30030141", "30030153", "30030283", "30030290",
#                   "30030257", "30030464",
#                   "30030135", "30030132", "30030025", "30030284", "30030920", "30030300", "30030960", "30030774",
#                   "30030659", "30030788",
#                   "30030663", "30030824", "30030286", "30030364"
#                   ],
#             "3": ["30030481", "30030090", "30031427", "30030921", "30031021", "30030234", "30030614", "30031066",
#                   "30031390", "30030145",
#                   "30031109", "30031119", "30030548", "30030559", "30031221", "30031079", "30031017", "30020329",
#                   "30030587", "30030552",
#                   "30030727", "30031043", "30031301", "30031294", "30030909", "30031365", "30030730", "30030876",
#                   "30031075", "30031188",
#                   "30030192", "30031322", "30030846", "30030106", "30030121", "30030125", "30031457"
#                   ],
#         },
#         "wz0201002": {
#             "2": ["30030607", "30030904", "30030763", "30030746", "30031085", "30030612", "30031355", "30031051",
#                   "30031077", "30030100",
#                   "30031237", "30031315", "30031453", "30021185", "30020935", "30021582", "30031135", "30030251",
#                   "30020454", "30030693",
#                   "30030020", "30030848", "30031112", "30030093", "30030964", "30030733", "30030972", "30030749",
#                   "30030014", "30031488",
#                   "30030563", "30030978", "30030957", "30030523", "30030413", "30030112", "30030468", "30030644",
#                   "30030432", "30030057",
#                   "30030064", "30030880", "30030658", "30030687"
#                   ],
#             "3": ["30030205", "30030209", "30031278", "30031015", "30030389", "30030652", "30030263", "30030765",
#                   "30030258", "30031234",
#                   "30030311", "30031465", "30031425", "30031381", "30030089", "30031332", "30030074", "30030361",
#                   "30031474", "30031201",
#                   "30030676", "30030976", "30031035", "30031033", "30030124", "30030292", "30030671", "30030578",
#                   "30030629", "30030959",
#                   "30031424", "30030474", "30030682", "30030937", "30030907", "30030012", "30031239", "30030172",
#                   "30031265"
#                   ]
#         },
#         "wz0201003": {
#             "2": ["30031424", "30030474", "30030682", "30030937", "30030907", "30030012", "30031239", "30030172",
#                   "30031265", "30031294",
#                   "30030909", "30031365", "30030730", "30030876", "30031075", "30031188", "30031149", "30030212",
#                   "30030192", "30031322",
#                   "30030846"],
#             "3": ["30030776", "30030786", "30030211", "30030859", "30031464", "30031369", "30031462", "30030829",
#                   "30031114", "30031459",
#                   "30030560", "30030943", "30030084", "30030564", "30030576", "30030052", "30030139", "30031147",
#                   "30030106", "30030121",
#                   "30030125", "30031457", "30030057", "30030064", "30030880", "30030658", "30030687"]
#         }
#     }
#     return cheatlist[shelfCode][str(layer)]

# @server_utils.time_calc
# def book_to_barcode(cv_image):
#     cv2.imwrite("./image/" + str(time.time()) + ".png", cv_image)
#     text = spine_text(cv_image)
#     cheat_list = get_now_shelf_books_tmp("wz0101003", 1)
#
#     # text = "WOMAN SAID.女人说：吉林出版集团欣赏他、鼓励他、包容他APPRECIATE HIMENCOURAGED HIM新北方华女见書土成社EMBRACE HIM"
#     _, top_ten_image_name = PictureSimilarity_model.similar_search(
#         vector_query=np.array(
#             [PictureSimilarity_model.feature_extractor(Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)))]),
#         top_k=20)
#     barcodes = []
#     logger.info(top_ten_image_name)
#     for image_name in top_ten_image_name.tolist()[0]:
#         barcodes.append(image_name.split(".")[0])
#     res = requests.post("http://10.0.0.120:8080/feature/getByBarcodes", json=barcodes)
#     ocrtext_list = []
#     ocrtext_barcode = {}
#     for index, item in enumerate(res.json()["data"]):
#         # print("index:", index)
#         # print("barcode:", item["barcode"])
#         # print("ocrtext:", item["ocrtext"])
#         ocrtext_list.append(item["ocrtext"])
#         ocrtext_barcode[item["ocrtext"]] = item["barcode"]
#     scores = TextSimilarity_model.similarity(text, ocrtext_list)
#     logger.info(scores.argmax())
#     logger.info(ocrtext_list[scores.argmax()])
#     logger.info(ocrtext_barcode[ocrtext_list[scores.argmax()]])
#     barcode = ocrtext_barcode[ocrtext_list[scores.argmax()]]
#     return barcode