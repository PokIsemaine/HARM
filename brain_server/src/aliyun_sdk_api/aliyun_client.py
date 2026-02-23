import asyncio
import json
import os
import random
from typing import Optional
from alibabacloud_ecs20140526.client import Client as Ecs20140526Client  # type: ignore
from alibabacloud_vpc20160428.client import Client as Vpc20160428Client  # type: ignore
from alibabacloud_tea_openapi import models as open_api_models
from alibabacloud_ecs20140526 import models as ecs_20140526_models
from alibabacloud_vpc20160428 import models as vpc_20160428_models
from alibabacloud_tea_util import models as util_models
from alibabacloud_tea_util.client import Client as UtilClient
from loguru import logger
from Tea.exceptions import TeaException

from aliyun_sdk_api.rate_limiter import GlobalAPIRateManager
from common.bs_config import BSConfig
from server_resource.ecs_instance import ECSInstance, ECSInstanceState


class AliyunClient:
    def __init__(self, config: BSConfig):
        self.ecs_client = self.create_ecs_client()
        self.vpc_client = self.create_vpc_client()
        self.region_id = os.getenv("REGION_ID", "cn-hongkong")
        self.image_id = os.getenv("IMAGE_ID")
        self.security_group_id = os.getenv("SECURITY_GROUP_ID")
        self.key_pair_name = os.getenv("KEY_PAIR_NAME")
        self.max_retries = 5
        self.wait_time = 5
        self.rate_manager = GlobalAPIRateManager()
        self.config = config
        # TODO: Pagination not implemented, hardcode to 100
        self.page_size = 100

    @staticmethod
    def create_ecs_client() -> Ecs20140526Client:
        """
        Creates and returns an instance of Ecs20140526Client configured with credentials and endpoint.

        The function retrieves the Alibaba Cloud Access Key ID and Access Key Secret from the environment
        variables 'ALIBABA_CLOUD_ACCESS_KEY_ID' and 'ALIBABA_CLOUD_ACCESS_KEY_SECRET', respectively.
        It sets the ECS endpoint to 'ecs.{self.region_id}.aliyuncs.com'.

        Returns:
            Ecs20140526Client: An initialized ECS client for interacting with Alibaba Cloud ECS services.

        Note:
            For production code, it is recommended to use a more secure credential configuration method.
            See: https://help.aliyun.com/document_detail/378659.html
            Endpoint: https://api.aliyun.com/product/Ecs
        """
        config = open_api_models.Config(
            access_key_id=os.environ["ALIBABA_CLOUD_ACCESS_KEY_ID"],
            access_key_secret=os.environ["ALIBABA_CLOUD_ACCESS_KEY_SECRET"],
        )
        region_id = os.getenv("REGION_ID", "cn-hongkong")
        config.endpoint = f"ecs.{region_id}.aliyuncs.com"
        return Ecs20140526Client(config)

    @staticmethod
    def create_vpc_client() -> Vpc20160428Client:
        config = open_api_models.Config(
            access_key_id=os.environ["ALIBABA_CLOUD_ACCESS_KEY_ID"],
            access_key_secret=os.environ["ALIBABA_CLOUD_ACCESS_KEY_SECRET"],
        )
        region_id = os.getenv("REGION_ID", "cn-hongkong")
        config.endpoint = f"vpc.{region_id}.aliyuncs.com"
        return Vpc20160428Client(config)

    async def create_instance(
        self,
        instance_type: str,
        count: int,
        spot: bool = True,
        mock=True,
        dry_run=True,
        instance_name: str = "executor",
    ) -> list[str]:
        if mock:
            instance_ids = await self._mock_create_instance(instance_type, count, spot)
        else:
            instance_ids = await self._real_create_instance(instance_type, count, spot, dry_run, instance_name)
        return instance_ids

    async def _call_api_with_rate_limit(self, api_name: str, api_call, *args, **kwargs):
        """General method for API calls with rate limit control"""
        limiter = self.rate_manager.get_limiter(api_name, 0)

        max_throttle_retries = 3
        throttle_retry = 0
        max_timeout_retries = 3  # Timeout retry count
        timeout_retry = 0

        while throttle_retry <= max_throttle_retries:
            try:
                # Acquire call permission
                await limiter.acquire()

                # Execute API call
                result = await api_call(*args, **kwargs)

                # Record success
                limiter.record_success()
                return result

            except TeaException as error:
                if error.code == "Throttling":
                    limiter.record_throttle()
                    throttle_retry += 1

                    if throttle_retry > max_throttle_retries:
                        logger.error(f"API {api_name} throttled too many times, giving up")
                        raise error

                    # Exponential backoff
                    backoff_time = 2.0**throttle_retry + random.uniform(0, 1)
                    logger.warning(
                        f"API {api_name} throttled, retry {throttle_retry}/{max_throttle_retries} after {backoff_time:.2f}s"
                    )
                    await asyncio.sleep(backoff_time)
                    continue
                else:
                    # Directly throw other errors
                    raise error
            except Exception as error:
                # Handle timeout and connection errors
                error_msg = str(error)
                error_type = type(error).__name__

                # Check if it's a timeout or connection error
                is_timeout_error = (
                    "timeout" in error_msg.lower()
                    or "connection" in error_msg.lower()
                    or error_type == "UnretryableException"
                )

                if is_timeout_error:
                    timeout_retry += 1

                    if timeout_retry > max_timeout_retries:
                        logger.error(f"API {api_name} timeout too many times, giving up: {error_msg}")
                        raise error

                    # Timeout retry uses longer wait time
                    backoff_time = 3.0 * timeout_retry + random.uniform(0, 2)
                    logger.warning(
                        f"API {api_name} connection/timeout error, retry {timeout_retry}/{max_timeout_retries} after {backoff_time:.2f}s: {error_msg}"
                    )
                    await asyncio.sleep(backoff_time)
                    continue
                else:
                    # Directly throw other errors
                    raise error

    async def _adaptive_sleep(self, interval: float):
        """Adaptive sleep with random jitter"""
        jitter = random.uniform(0, interval * 0.15)
        await asyncio.sleep(interval + jitter)

    async def _real_create_instance(
        self, instance_type: str, count: int, spot: bool, dry_run: bool = True, instance_name: str = "executor"
    ) -> list[str]:
        # Use real API to create instance
        client = self.create_ecs_client()
        system_disk = ecs_20140526_models.RunInstancesRequestSystemDisk(size="100", category="cloud_essd")
        zone_id = self.get_available_zone(instance_type, spot)
        if not zone_id:
            logger.error(f"No available zone found for instance type {instance_type}.")
            raise ValueError(f"No available zone found for instance type {instance_type}.")
        v_switch_id = self.get_available_vswitch_id(zone_id)
        if not v_switch_id:
            logger.error(f"No available VSwitch found in zone {zone_id}.")
            raise ValueError(f"No available VSwitch found in zone {zone_id}.")

        run_instances_request = ecs_20140526_models.RunInstancesRequest(
            region_id=self.region_id,
            image_id=self.image_id,
            instance_type=instance_type,
            security_group_id=self.security_group_id,
            zone_id=zone_id,
            v_switch_id=v_switch_id,
            instance_charge_type="PostPaid",
            system_disk=system_disk,
            instance_name=instance_name,
            unique_suffix=True,
            password_inherit=True,
            internet_max_bandwidth_out=5,
            amount=count if not dry_run else 1,  # If dry_run, only create one instance
            key_pair_name=self.key_pair_name,
            io_optimized="optimized",
            spot_strategy="SpotAsPriceGo" if spot else "NotSpot",
            # spot_duration=1 if spot else None
            # Pre-check
            dry_run=dry_run,
        )
        runtime = util_models.RuntimeOptions()
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Creating ECS instance of type {instance_type} with spot: {spot}")
                responces = await client.run_instances_with_options_async(run_instances_request, runtime)
                logger.info(f"Create instance success, instance_id: {responces.body.instance_id_sets.instance_id_set}")
                return responces.body.instance_id_sets.instance_id_set
            except TeaException as error:
                if error.code == "DryRunOperation":
                    logger.info("Dry run successful, no instance created.")
                    return []
                if attempt < self.max_retries:
                    logger.warning(
                        f"Unexpected error occurred: {error}. Retrying in {self.wait_time}s... (attempt {attempt + 1}/{self.max_retries})"
                    )
                    await asyncio.sleep(self.wait_time)
                    continue
                else:
                    logger.exception(f"Error message: {error.message}")
                    logger.error(f"Recommend: {error.data.get('Recommend')}")
                    UtilClient.assert_as_string(error.message)
                    raise error
            except Exception as error:
                logger.exception(f"Failed to create instance after {self.max_retries} attempts. Last error: {error}")
                raise error
        # Ensure a return value if all retries fail
        return []

    async def _mock_create_instance(self, instance_type: str, count: int, spot: bool) -> list[str]:
        # Mock method prepares instances to be requested in advance, then returns a list of instance IDs for testing
        # After return, it doesn't mean instances can be used, instance status must be checked to be Running
        """
        Mock method to simulate the creation of an ECS instance.

        This method is a placeholder for the actual implementation of instance creation.
        It currently does not perform any operations and is intended for testing purposes only.

        Args:
            instance_type (str): The type of ECS instance to create.
            spot (bool): Indicates whether the instance is a spot instance or not.
        """
        logger.info(f"Mock creating ECS instances: type={instance_type}, count={count}, spot={spot}")
        ecs_instances = await self.async_describe_instances()
        instance_list = list[str]()
        create_count = 0
        for instance_id, instance in ecs_instances.items():
            logger.info(f"find instance type: {instance.vm_spec_id} state: {instance.state}")
            if create_count >= count:
                break
            if instance.vm_spec_id == instance_type and instance.state == ECSInstanceState.NotOwned:
                create_count += 1
                instance_list.append(instance_id)
        if not instance_list:
            logger.warning(f"No mock instances found for type {instance_type}, returning empty list.")
        else:
            logger.info(f"Mock created instances: {instance_list}.")
        return instance_list

    # Asynchronously wait for instance status to become "Running" and HealthStatus to be "OK"
    async def await_instance_status_to_running_async(self, instance_ids: list[str], recheck_count=1) -> None:
        if not instance_ids:
            return

        logger.info(f"Waiting for instance IDs {instance_ids} to be in 'Running' status with 'OK' health.")

        try:
            success_count = 0
            base_sleep = 1.0
            max_sleep = 60.0
            current_sleep = base_sleep

            while success_count < recheck_count:
                try:
                    # Paginate to get full status of all instances
                    all_instance_statuses = []
                    page_number = 1

                    while True:
                        request = ecs_20140526_models.DescribeInstancesFullStatusRequest(
                            region_id=self.region_id,
                            instance_id=instance_ids,
                            status="Running",
                            page_size=self.page_size,
                            page_number=page_number,
                        )
                        runtime = util_models.RuntimeOptions()

                        # Use global rate limit to call API
                        responses = await self._call_api_with_rate_limit(
                            "describe_instances_full_status",
                            self.ecs_client.describe_instances_full_status_with_options_async,
                            request,
                            runtime,
                        )

                        instance_status_list = responses.body.instance_full_status_set.instance_full_status_type
                        all_instance_statuses.extend(instance_status_list)

                        # Check if there are more pages
                        total_count = responses.body.total_count
                        current_page_count = len(instance_status_list)

                        logger.debug(
                            f"Retrieved {len(all_instance_statuses)}/{total_count} instance statuses, "
                            f"page {page_number}, current_page_size={current_page_count}"
                        )

                        # If current page has fewer instances than page_size, or all instances are retrieved, end pagination
                        if current_page_count < self.page_size or len(all_instance_statuses) >= total_count:
                            break

                        # Continue to next page
                        page_number += 1

                        # Add small delay between page requests
                        await self._adaptive_sleep(0.1)

                    # Check all instance status
                    all_ok = len(all_instance_statuses) == len(instance_ids) and all(
                        instance_status.health_status.name == "Ok" for instance_status in all_instance_statuses
                    )

                    if all_ok:
                        success_count += 1
                        # Reduce wait time appropriately after success
                        current_sleep = max(base_sleep, current_sleep * 0.9)
                        logger.debug(f"Instance status check {success_count}/{recheck_count} for IDs {instance_ids}.")
                    else:
                        success_count = 0
                        # Status not OK, increase wait time appropriately
                        current_sleep = min(max_sleep, current_sleep * 1.2)
                        logger.debug(
                            f"Instances {instance_ids} not ready yet, will check again in {current_sleep:.1f}s"
                        )

                    # Wait if need to continue checking
                    if success_count < recheck_count:
                        await self._adaptive_sleep(current_sleep)

                except TeaException as error:
                    if error.code != "Throttling":  # Rate limit error already handled in _call_api_with_rate_limit
                        logger.exception(
                            f"Error while describing instances {instance_ids} full status: {error.message}"
                        )
                        recommend = error.data.get("Recommend", "") if error.data else ""
                        if recommend:
                            logger.error(f"Recommend: {recommend}")
                        UtilClient.assert_as_string(error.message)
                        raise error
        except Exception as error:
            logger.exception(f"Unexpected error: {str(error)}")
            UtilClient.assert_as_string(str(error))
            raise error

    async def describe_instance_status_async(self, instance_ids: list[str]):
        """
        Paged query instance status information

        Args:
            instance_ids: List of instance IDs

        Returns:
            list: List of all instance status information
        """
        logger.info(f"Describing instance status for instance IDs: {instance_ids}")

        all_instance_statuses = []
        page_number = 1

        while True:
            request = ecs_20140526_models.DescribeInstanceStatusRequest(
                region_id=self.region_id, instance_id=instance_ids, page_size=self.page_size, page_number=page_number
            )

            try:
                # Use rate limit control to call API
                responses = await self._call_api_with_rate_limit(
                    "describe_instance_status",
                    self.ecs_client.describe_instance_status_with_options_async,
                    request,
                    util_models.RuntimeOptions(),
                )

                instance_status_list = responses.body.instance_statuses.instance_status
                all_instance_statuses.extend(instance_status_list)

                # Check if there are more pages
                total_count = responses.body.total_count
                current_page_count = len(instance_status_list)

                logger.debug(
                    f"Retrieved {len(all_instance_statuses)}/{total_count} instance statuses, "
                    f"page {page_number}, current_page_size={current_page_count}"
                )

                # End pagination if current page has fewer instances than page_size or all instances are retrieved
                if current_page_count < self.page_size or len(all_instance_statuses) >= total_count:
                    logger.debug(f"Retrieved all {len(all_instance_statuses)} instance statuses.")
                    break

                # Continue to next page
                page_number += 1

                # Add small delay between page requests to avoid triggering rate limit
                await self._adaptive_sleep(0.2)

            except TeaException as error:
                logger.error(f"Error message: {error.message}")
                logger.error(f"Recommend: {error.data.get('Recommend', '')}")
                UtilClient.assert_as_string(error.message)
                raise error
            except Exception as error:
                logger.error(f"Unexpected error: {str(error)}")
                UtilClient.assert_as_string(str(error))
                raise error

        return all_instance_statuses

    # Query detailed instance information and build ECSInstance object, note that returned ECSInstance may not be connected
    async def async_describe_instances(
        self,
        instance_ids: Optional[list[str]] = None,
        filter_scheduler_id: Optional[str] = os.environ.get("SCHEDULER_INSTANCE_ID", None),
        build_conn=True,
    ) -> dict[str, ECSInstance]:
        """
        Retrieves and constructs a dictionary of ECSInstance objects representing ECS instances in the region.

        Args:
            instance_ids: Optional list of instance IDs to filter
            filter_scheduler_id: Instance ID to exclude from results
            build_conn: Whether to build SSH connections to running instances

        Returns:
            dict[str, ECSInstance]: A dictionary where keys are instance IDs and values are ECSInstance objects.

        Raises:
            TeaException: If the API call fails
        """
        ecs_instance_list = {}
        page_number = 1

        while True:
            describe_instances_request = ecs_20140526_models.DescribeInstancesRequest(
                region_id=self.region_id, page_size=self.page_size, page_number=page_number
            )

            if instance_ids:
                describe_instance_ids = json.dumps(instance_ids)
                logger.debug(f"Describing instances with IDs: {describe_instance_ids}, page: {page_number}")
                describe_instances_request.instance_ids = describe_instance_ids

            runtime = util_models.RuntimeOptions()

            try:
                # Use rate limit control to call API
                response = await self._call_api_with_rate_limit(
                    "describe_instances",
                    self.ecs_client.describe_instances_with_options_async,
                    describe_instances_request,
                    runtime,
                )

                logger.debug(
                    f"Response from DescribeInstances page {page_number}: total={response.body.total_count}, current_page_size={len(response.body.instances.instance)}"
                )

                # Concurrently build instance connections
                tasks = []
                for instance in response.body.instances.instance:
                    if filter_scheduler_id and instance.instance_id == filter_scheduler_id:
                        logger.debug(f"Skipping instance {instance.instance_id} as it matches the filter scheduler ID.")
                        continue

                    task = self._build_ecs_instance(instance, build_conn)
                    tasks.append(task)

                # Concurrently execute all instance build tasks
                if tasks:
                    instances = await asyncio.gather(*tasks, return_exceptions=True)
                    for result in instances:
                        if isinstance(result, Exception):
                            logger.error(f"Failed to build instance: {result}")
                            continue
                        if result:
                            ecs_instance_list[result.instance_id] = result

                # Check if there are more pages
                total_count = response.body.total_count
                current_page_count = len(response.body.instances.instance)

                # End pagination if current page has fewer instances than page_size or all instances are retrieved
                if current_page_count < self.page_size or len(ecs_instance_list) >= total_count:
                    logger.debug(f"Retrieved all {len(ecs_instance_list)} ECS instances in region {self.region_id}.")
                    break

                # Continue to next page
                page_number += 1

                # Add small delay between page requests to avoid triggering rate limit
                await self._adaptive_sleep(0.2)

            except TeaException as error:
                logger.error(f"Error message: {error.message}")
                logger.error(f"Recommend: {error.data.get('Recommend', '')}")
                UtilClient.assert_as_string(error.message)
                raise error
            except Exception as error:
                logger.error(f"Unexpected error: {str(error)}")
                UtilClient.assert_as_string(str(error))
                raise error

        return ecs_instance_list

    async def _build_ecs_instance(self, instance, build_conn: bool) -> Optional[ECSInstance]:
        """Build single ECS instance object"""
        try:
            instance_id = instance.instance_id
            private_ip = (
                instance.vpc_attributes.private_ip_address.ip_address[0]
                if instance.vpc_attributes.private_ip_address.ip_address
                else ""
            )
            public_ip = instance.public_ip_address.ip_address[0] if instance.public_ip_address.ip_address else ""

            ecs_instance = (
                ECSInstance()
                .set_user(os.getenv("USER"))
                .set_password(os.getenv("PASSWORD"))
                .set_instance_id(instance_id)
                .set_private_ip(private_ip)
                .set_public_ip(public_ip)
                .set_port(22)
                .set_vm_spec_id(instance.instance_type)
                .set_config(self.config)
            )

            # Only build if status is Running and connection is needed
            if instance.status == "Running" and build_conn:
                ecs_instance = await ecs_instance.async_build()

            return ecs_instance

        except Exception as e:
            logger.error(f"Failed to build ECS instance {instance.instance_id}: {e}")
            return None

    def get_available_zone(self, instance_type: str, spot: bool = True) -> Optional[str]:
        """
        Query which available zone can purchase the specified instance type
        """
        describe_available_resource_request = ecs_20140526_models.DescribeAvailableResourceRequest(
            region_id=self.region_id,
            destination_resource="InstanceType",
            instance_type=instance_type,
            spot_strategy="SpotAsPriceGo" if spot else "NotSpot",
        )
        runtime = util_models.RuntimeOptions()
        try:
            res = self.ecs_client.describe_available_resource_with_options(describe_available_resource_request, runtime)
            logger.debug(f"Available zones for instance type {instance_type}: {res.body.available_zones}")
            for zone in res.body.available_zones.available_zone:
                for resource in zone.available_resources.available_resource:
                    for supported_reource in resource.supported_resources.supported_resource:
                        if supported_reource.status == "Available" and supported_reource.status_category == "WithStock":
                            logger.debug(f"Instance Type: {instance_type}, Zone: {zone.zone_id}")
                            return zone.zone_id
            logger.warning(f"No available zones found for instance type {instance_type}.")
            return None
        except Exception as error:
            logger.error(f"Error message: {str(error)}")
            logger.error(f"Recommend: {getattr(error, 'data', {}).get('Recommend', '')}")
            UtilClient.assert_as_string(str(error))
            raise error

    def get_available_vswitch_id(self, zone_id: str) -> Optional[str]:
        """
        Query VSwitch ID for specified availability zone
        """
        describe_vswitches_request = vpc_20160428_models.DescribeVSwitchesRequest(
            region_id=self.region_id,
            zone_id=zone_id,
        )
        runtime = util_models.RuntimeOptions()
        try:
            res = self.vpc_client.describe_vswitches_with_options(describe_vswitches_request, runtime)
            for vswitch in res.body.v_switches.v_switch:
                if vswitch.status == "Available":
                    logger.debug(f"Available VSwitch ID: {vswitch.v_switch_id} in Zone: {zone_id}")
                    return vswitch.v_switch_id
            logger.warning(f"No available VSwitch found in zone {zone_id}.")
            return None
        except Exception as error:
            logger.error(f"Error message: {str(error)}")
            logger.error(f"Recommend: {getattr(error, 'data', {}).get('Recommend', '')}")
            UtilClient.assert_as_string(str(error))
            raise error

    async def delete_instances_by_id_async(self, instance_ids: list[str], max_retries: int = 8, wait_time=5) -> None:
        delete_instances_request = ecs_20140526_models.DeleteInstancesRequest(
            region_id=self.region_id, instance_id=instance_ids, force=True
        )
        runtime = util_models.RuntimeOptions()

        for attempt in range(max_retries):
            try:
                # Try to delete instances
                result = await self.ecs_client.delete_instances_with_options_async(delete_instances_request, runtime)
                logger.info(f"Successfully deleted instances: {instance_ids}")
                return result
            except Exception as e:
                if "IncorrectInstanceStatus.Initializing" in str(e):
                    if attempt < max_retries:
                        logger.warning(
                            f"Instances {instance_ids} are initializing, retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})"
                        )
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        logger.error(f"Failed to delete instances after {max_retries} attempts: {e}")
                        raise
                else:
                    logger.error(f"Failed to delete instances: {e}")
                    raise
