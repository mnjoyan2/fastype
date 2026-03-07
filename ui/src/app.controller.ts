import { Body, Controller, Post, HttpException, HttpStatus } from '@nestjs/common';
import type { InferDto } from './app.service';
import { AppService } from './app.service';

@Controller('api')
export class AppController {
  constructor(private readonly appService: AppService) {}

  @Post('generate')
  async generate(@Body() dto: InferDto) {
    if (!dto.prompt || dto.prompt.trim() === '') {
      throw new HttpException('prompt is required', HttpStatus.BAD_REQUEST);
    }
    const completion = await this.appService.infer(dto);
    return { prompt: dto.prompt, completion };
  }
}
