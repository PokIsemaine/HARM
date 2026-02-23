import asyncio
import os
from typing import Optional, Self
import aiohttp
import asyncssh
from loguru import logger
from common.bs_config import BSConfig
from server_resource.executor_state import ExecutorState


class ECSInstanceState:
    NotOwned = "NotOwned"
    OwnedNotAlloc = "OwnedNotAlloc"
    Allocated = "Allocated"
    Interrupted = "Interrupted"


class ECSInstance:
    def __init__(self):
        self.instance_id: str = None
        self.private_ip: str = None
        self.public_ip: str = None
        self.user = None
        self.port = 22
        self.key_filename = None
        self.password = None
        self.vm_spec_id = None
        self.async_conn: Optional[asyncssh.SSHClientConnection] = None
        self.state = ECSInstanceState.NotOwned
        self.bind_rr_id = None  # Bound resource request ID
        self.serverless_ballista_dir = os.getenv("SERVERLESS_BALLISTA_DIR")
        self.scheduler_host = os.getenv("SCHEDULER_HOST", "localhost")
        self.executor_state: ExecutorState = ExecutorState.STOPPED
        self.config = None

    def __repr__(self):
        return (
            f"ECSInstance(instance_id={self.instance_id}, private_ip={self.private_ip}, "
            f"public_ip={self.public_ip}, user={self.user}, port={self.port}, "
            f"vm_spec_id={self.vm_spec_id}, state={self.state}, bind_rr_id={self.bind_rr_id})"
        )

    def set_instance_id(self, instance_id) -> Self:
        self.instance_id = instance_id
        return self

    def set_private_ip(self, private_ip) -> Self:
        self.private_ip = private_ip
        return self

    def set_public_ip(self, public_ip) -> Self:
        self.public_ip = public_ip
        return self

    def set_user(self, user) -> Self:
        self.user = user
        return self

    def set_port(self, port) -> Self:
        self.port = port
        return self

    def set_password(self, password) -> Self:
        self.password = password
        return self

    def set_vm_spec_id(self, vm_spec_id) -> Self:
        self.vm_spec_id = vm_spec_id
        return self

    def set_config(self, config: BSConfig) -> Self:
        self.config = config
        return self

    async def async_build(self) -> Self:
        self.async_conn = await self._async_connect()
        return self

    async def async_force_reset_executor(self):
        self.executor_state = ExecutorState.STOPPING
        await self.async_clean_executor()
        self.executor_state = ExecutorState.STOPPED
        await self.async_start_executor()
        self.executor_state = ExecutorState.STARTING

    async def async_bind_request_id(self, request_id):
        """Bind resource request ID and start executor"""
        logger.info(f"Binding request ID {request_id} to ECS instance {self}")
        if self.async_conn is None:
            logger.debug(f"Connection is None for ECS instance {self.instance_id}, reconnecting...")
            self.async_conn = await self._async_connect(max_retries=3)
        self.bind_rr_id = request_id
        self.state = ECSInstanceState.Allocated

        while self.executor_state == ExecutorState.STARTING:
            logger.info(f"Executor of Instance {self.instance_id} is starting, waiting...")
            await asyncio.sleep(2)

        match self.executor_state:
            case ExecutorState.IDLE:
                logger.info(
                    f"Executor of Instance {self.instance_id} is idle, binding request ID {request_id}, IDLE to RUNNING."
                )
                self.update_executor_running()
            case ExecutorState.RUNNING:
                logger.warning(f"Executor of Instance {self.instance_id} is already running.")
            case ExecutorState.STOPPING | ExecutorState.FAILED | ExecutorState.STOPPED:
                logger.info(f"Starting executor on Instance {self.instance_id}.")
                await self.async_force_reset_executor()

    def unbind(self):
        """Unbind resource request ID"""
        self.bind_rr_id = None
        self.state = ECSInstanceState.OwnedNotAlloc
        self.executor_state = ExecutorState.IDLE
        logger.info(
            f"Unbound request ID from ECS instance {self.instance_id}, state set to OwnedNotAlloc and executor set to IDLE."
        )

    def update_executor_idle(self):
        self.executor_state = ExecutorState.IDLE

    def update_executor_running(self):
        self.executor_state = ExecutorState.RUNNING

    # TODO Don't use password for login
    async def _async_connect(self, max_retries: int = 3, base_delay: float = 1.0):
        """Create async SSH connection with retry mechanism.

        Args:
            max_retries: Maximum number of retries
            base_delay: Base delay in seconds, using exponential backoff strategy

        Returns:
            asyncssh.SSHClientConnection: SSH connection object

        Raises:
            Exception: Throws the last exception after all retries fail
        """
        kwargs = {}
        if self.password:
            kwargs["password"] = self.password

        last_exception = None

        for attempt in range(max_retries):
            try:
                logger.info(
                    f"Attempt {attempt + 1}/{max_retries}: Connecting to {self.private_ip} "
                    f"with user {self.user} and port {self.port}"
                )

                conn = await asyncssh.connect(
                    host=self.private_ip,
                    username=self.user,
                    port=self.port,
                    known_hosts=None,  # Skip host key verification
                    **kwargs,
                )

                logger.info(f"Successfully connected to {self.private_ip} on attempt {attempt + 1}")
                return conn

            except (asyncssh.Error, OSError, asyncio.TimeoutError) as e:
                last_exception = e
                logger.warning(
                    f"Attempt {attempt + 1}/{max_retries} failed to connect to {self.private_ip}: {type(e).__name__}: {e}"
                )

                # If not the last attempt, wait and retry
                if attempt < max_retries - 1:
                    # Exponential backoff strategy: base_delay * 2^attempt, max 10 seconds
                    wait_time = min(base_delay * (2**attempt), 10.0)
                    logger.info(f"Waiting {wait_time:.1f} seconds before retry...")
                    await asyncio.sleep(wait_time)

            except Exception as e:
                # Other unexpected exceptions, log and raise directly
                logger.error(f"Unexpected error connecting to {self.private_ip}: {type(e).__name__}: {e}")
                raise

        # All retries failed
        logger.error(
            f"Failed to connect to {self.private_ip} after {max_retries} attempts. "
            f"Last error: {type(last_exception).__name__}: {last_exception}"
        )
        raise last_exception

    async def async_run(self, command, retry_count=5) -> tuple[bool, str | Exception]:
        """Execute command asynchronously.

        Returns:
            tuple: (success: bool, result: str | Exception)
                - When success=True, result is the command output
                - When success=False, result is the exception object
        """
        original_retry_count = retry_count

        while retry_count > 0:
            try:
                if self.async_conn is None or self.async_conn.is_closed():
                    self.async_conn = await self._async_connect()

                result = await self.async_conn.run(command, check=False)

                if result.stdout.strip():
                    logger.debug("stdout: " + result.stdout.strip())

                if result.exit_status != 0 and result.stderr:
                    logger.warning(f"Command stderr: {result.stderr.strip()}")
                    # Command execution failed but SSH connection is normal
                    if result.exit_status != 0:
                        error = RuntimeError(
                            f"Command exited with status {result.exit_status}: {result.stderr.strip()}"
                        )
                        return False, error

                return True, result.stdout.strip()

            except (asyncssh.Error, OSError) as e:
                retry_count -= 1
                logger.warning(f"Command execution error: {e}, retries left: {retry_count}")

                if retry_count == 0:
                    logger.error("Max retries reached, cannot execute command")
                    return False, e

                # Reconnect
                try:
                    if self.async_conn and not self.async_conn.is_closed():
                        self.async_conn.close()
                except:
                    pass
                self.async_conn = None

                # Exponential backoff
                wait_time = 0.5 * min(2 ** (original_retry_count - retry_count), 10)
                logger.info(f"Waiting {wait_time} seconds before retry...")
                await asyncio.sleep(wait_time)

        return False, RuntimeError(f"Command failed after {original_retry_count} retries")

    async def async_clean_executor(self):
        """Clean up executor asynchronously"""
        self.executor_state = ExecutorState.STOPPING
        cmd = f"sh {self.serverless_ballista_dir}/clean_executor.sh {self.instance_id} {self.bind_rr_id}> {self.serverless_ballista_dir}/executor_{self.instance_id}_{self.bind_rr_id}.log 2>&1"
        result = await self.async_run(cmd)
        if result[0]:
            logger.info(f"Executor on Instance {self.instance_id} cleaned successfully.")
            self.executor_state = ExecutorState.STOPPED
        return result

    async def async_start_executor(self):
        """Start executor asynchronously"""
        if not self.vm_spec_id or not self.instance_id or not self.scheduler_host:
            logger.error("Missing required attributes to start executor")
            return None

        if self.config is None:
            logger.error("Configuration is not set, cannot start executor.")
            return None

        executor_mode = self.config.executor_mode
        cmd = f"nohup sh {self.serverless_ballista_dir}/executor_start.sh {self.scheduler_host} {self.vm_spec_id} {self.instance_id} {self.bind_rr_id} {executor_mode}>> {self.serverless_ballista_dir}/executor_{self.instance_id}_{self.bind_rr_id}.log 2>&1 &"
        logger.info(cmd)
        result = await self.async_run(cmd)
        if result[0]:
            self.executor_state = ExecutorState.STARTING
        return result

    async def async_close(self):
        """Close connection asynchronously"""
        if self.async_conn and not self.async_conn.is_closed():
            self.async_conn.close()
            await self.async_conn.wait_closed()

    async def collect_monitor_file(self, job_record_name: str, stage_id: int, timeout: int = 3, max_retries: int = 3):
        """
        Collect monitor file with timeout and retry mechanism.

        Args:
            job_id: Job ID
            stage_id: Stage ID
            timeout: Single request timeout in seconds
            max_retries: Maximum number of retries

        Returns:
            str: Returns file path on success, None on failure
        """
        if self.config is None:
            logger.error("Configuration is not set, cannot collect monitor file.")
            return None

        monitor_dir = self.config.run_data_dir / "resource_monitor_data" / job_record_name
        monitor_dir.mkdir(parents=True, exist_ok=True)
        filename = f"S{stage_id}_{self.instance_id}.jsonl"
        filepath = monitor_dir / filename

        url = f"http://{self.private_ip}:40061/monitor"

        for attempt in range(max_retries + 1):
            try:
                logger.info(
                    f"Attempt {attempt + 1}/{max_retries + 1}: Sending request to {url} to collect monitor file for instance {self.instance_id}"
                )

                timeout_config = aiohttp.ClientTimeout(total=timeout)
                async with aiohttp.ClientSession(timeout=timeout_config) as session:
                    async with session.get(url) as response:
                        logger.debug(f"Received response with status {response.status} from {url}")
                        if response.status == 200:
                            content = await response.text()
                            filepath.write_text(content, encoding="utf-8")
                            logger.info(f"Monitor file saved to {filepath}")
                            return str(filepath)
                        else:
                            logger.warning(
                                f"Attempt {attempt + 1}: Failed to collect monitor file from {self.instance_id}: HTTP {response.status}"
                            )
                            if attempt == max_retries:
                                logger.error(f"All attempts failed. Final status: {response.status}")
                                return None

            except asyncio.TimeoutError:
                logger.warning(f"Attempt {attempt + 1}: Request to {url} timed out after {timeout} seconds")
                if attempt == max_retries:
                    logger.error(f"All attempts failed due to timeout for instance {self.instance_id}")
                    return None

            except aiohttp.ClientError as e:
                logger.warning(f"Attempt {attempt + 1}: Client error occurred: {e}")
                if attempt == max_retries:
                    logger.error(f"All attempts failed due to client error for instance {self.instance_id}: {e}")
                    return None

            except Exception as e:
                logger.warning(f"Attempt {attempt + 1}: Unexpected error occurred: {e}")
                if attempt == max_retries:
                    logger.error(f"All attempts failed due to unexpected error for instance {self.instance_id}: {e}")
                    return None

            # If not the last attempt, wait a period before retrying
            if attempt < max_retries:
                wait_time = min(2**attempt, 10)  # Exponential backoff, max wait 10 seconds
                logger.info(f"Waiting {wait_time} seconds before retry...")
                await asyncio.sleep(wait_time)

        return None
